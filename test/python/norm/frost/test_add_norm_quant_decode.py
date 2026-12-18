# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The add + RMSNorm + quantize decode step (``cudnn.norm.frost.add_norm_quant_decode``): on the host the config's limits and tables,
the twenty-one forms and three launch arms, every typed decline of the entry (CPU tensors), the DSL gates (version, target, compiler),
the plan-time-only compile key, the launch facts, the lazy export, and the kernel's RENDERING for the claimed targets (the
instructions that define the sum tree and the rounding chain; the position of the dependent-launch wait; the form inside the first 100
characters of the symbol); on a cc 10.x device the bytes against the independent references of ``add_norm_quant_utils`` (the fp64
bracket of the normalized value, the residual, the E4M3 codes, the NVFP4 block scales and code bracket, the row form's scales and
codes), the exact cells, rows whose scale is decided by construction, the edge rows, rows whose sum of squares overflows, rows
whose add overflows, output ownership per output, caller-owned row scales whose last stride is not one, the bit-neutral arms, the wait behind a predecessor that released early, the release beside a dependent
launch, a chain of two steps, CUDA-graph replay, the warm path's allocation / synchronization discipline and the profiler's record
of a launch.

No cell arms a timer of its own: every device cell synchronizes under the suite's per-test watchdog (``CUDNN_TEST_TIMEOUT`` in
``test/python/conftest.py``), which a second in-process timer would replace and then disarm.  A trip of that watchdog on a launch is
a hang of a thread-block barrier of the kernel (one per reduction over the block: the row sum, and the row maximum of the row form)
-- audit the barrier table in the kernel's docstring; never a larger limit."""

import copy
import json
import os
import re
import subprocess
import sys
import textwrap
import threading
from dataclasses import asdict, replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from add_norm_quant_utils import (  # noqa: E402  (the form tables, the operand builders, the references and the device gate)
    ADD_OVERFLOW_COLUMNS,
    ADD_OVERFLOW_ROWS,
    ADD_OVERFLOW_TWIN_ROWS,
    BF16,
    E2M1_MIDPOINTS,
    E4M3,
    E4M3_ROW_FLOOR_BITS,
    E4M3_ROW_KNEE,
    E4M3_SCALES,
    EPS,
    FORMS,
    HIDDEN,
    LAUNCH_ARM_IDS,
    LAUNCH_ARMS,
    NVFP4_SCALES,
    OVERFLOW_COLUMN,
    OVERFLOW_ROWS,
    OVERFLOW_TWIN_ROW,
    ROW_SCALE_ANCHORS,
    ROW_SCALE_ROWS,
    ROW_SCALE_SPIKE_COLUMN,
    U8,
    _device_or_skip,
    add_overflow_expectation,
    add_overflow_operands,
    assert_nvfp4_codes,
    assert_reference,
    assert_y,
    default_scale,
    e2m1_codes,
    e4m3_codes,
    e4m3_row_codes,
    edge_operands,
    exact_operands,
    exact_signs,
    exact_targets,
    form_kwargs,
    fp32_eps,
    make_entry,
    make_operands,
    nvfp4_scale_bytes,
    overflow_operands,
    residual_reference,
    row_scale_operands,
    scale_bytes_layout_mask,
    scale_bytes_of_rows,
    scale_tensor,
    twin_form,
    unpack_e2m1,
    y_bracket,
)

from cudnn.frost import init_order  # noqa: E402
from cudnn.frost.capture import relaxed_capture_check  # noqa: E402
from cudnn.norm.frost import add_norm_quant_decode as entry  # noqa: E402
from cudnn.norm.frost.kernel import add_norm_quant_decode_config as kcfg  # noqa: E402
from init_order_schedules import (  # noqa: E402, F401  (settled_records is a fixture)
    DELAY,
    deterministic_fill,
    host_allocations,
    own_process,
    park,
    pooled,
    previous_owner,
    raw_capture,
    recycled_handle,
    settled_records,
    side_stream,
    spans_of,
    stand_ins,
    warm_fills,
)
from launch_records import assert_facts_equal_the_launch  # noqa: E402

pytestmark = [pytest.mark.L0]

I16, I32, F32 = torch.int16, torch.int32, torch.float32
ROWS = (1, 2, 3, 4, 8, 16, 17, 24, 32, 64, 128, 129, 160, 1024)
#: the largest row count of the cells that run every form, launch arm and replay: more rows than one scheduling wave holds
WAVE_ROWS = 1024
SYMBOL = "cudnn_kernel_cutlass_frost_add_rms_norm_quant_"


def _cfg(form="add-bf16-e4m3", arm=(None, None), hidden=HIDDEN, eps=EPS):
    return entry.make_cfg(hidden, eps, pdl=arm[0], pdl_release=arm[1], **form_kwargs(form))


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the config
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_config_constants_and_tables():
    """The limits with their derivation, the barrier table with its ledger and the shared-memory table as data: one thread block
    per row of ``hidden / 8`` threads in full warps; one thread-block barrier per reduction over the block, which every thread
    issues once (``issuing_lanes == participants``), and one shared-memory buffer per reduction, an fp32 slot per warp, written
    once and never refilled -- ONE of each (the row sum) in every form but the row form, which has a second pair (the row maximum);
    the NVFP4 scale geometry; the row ceiling inside the signed 32-bit element index and above one scheduling wave of every served
    part."""
    assert (kcfg.VEC, kcfg.SERVED_HIDDEN, kcfg.MAX_ROWS, kcfg.SM_THREADS, kcfg.ROW_ADDRESS_LIMIT) == (8, (5120,), 8192, 2048, 2**31 - 1)
    assert kcfg.QUANT_FORMS == ("e4m3_static", "nvfp4", "e4m3_row"), "the quant vocabulary is a literal: an appended form is a visible diff"
    cfg = _cfg()
    assert (cfg.THREADS, cfg.WARPS, cfg.SMEM_BYTES) == (640, 20, 80) and cfg.THREADS == cfg.HIDDEN // kcfg.VEC == 32 * cfg.WARPS
    assert kcfg.barrier_ledger(cfg) == dict(participants=640, issuing_lanes=640)
    table = kcfg.smem_table(cfg)
    assert len(table) == 1 and table[0]["bytes"] == 4 * cfg.WARPS == 80 and table[0]["elements"] == 20 and table[0]["lane_stride_bytes"] == 4
    assert table[0]["refilled"] is False, "the one buffer is written once and read once: nothing releases it"
    assert kcfg.barrier_table(cfg) == (dict(name="row_sum", guard="none", participants=640, issuing_lanes=640),)
    # the row form: a second reduction over the block (the row maximum) with a slot array and a thread-block barrier of its own
    row = _cfg("add-e4m3_row")
    assert (row.THREADS, row.WARPS, row.SMEM_BYTES, kcfg.ROW_SCALE_BYTES) == (640, 20, 160, 4)
    assert kcfg.barrier_ledger(row) == dict(participants=640, issuing_lanes=640), "the ledger of EACH barrier of the form"
    buffers = kcfg.smem_table(row)
    assert [b["name"] for b in buffers] == ["warp_sums", "warp_maxima"] and sum(b["bytes"] for b in buffers) == row.SMEM_BYTES
    for b in buffers:
        assert (b["bytes"], b["elements"], b["lane_stride_bytes"], b["refilled"]) == (80, 20, 4, False), f"{b['name']}: written once, read once"
    barriers = kcfg.barrier_table(row)
    assert [b["name"] for b in barriers] == ["row_sum", "row_max"] and barriers[0] == kcfg.barrier_table(cfg)[0]
    assert all(b["participants"] == b["issuing_lanes"] == row.THREADS == 640 for b in barriers), "every thread issues each barrier exactly once"
    assert "e4m3_row" in barriers[1]["guard"] and "compile time" in barriers[1]["guard"], "the second barrier is a compile-time fact of the form"
    for form, (_, _, _, quant) in FORMS.items():
        form_cfg, reductions = _cfg(form), 2 if quant == "e4m3_row" else 1
        assert len(kcfg.barrier_table(form_cfg)) == len(kcfg.smem_table(form_cfg)) == reductions and form_cfg.SMEM_BYTES == 80 * reductions, form
        assert (form_cfg.TAKES_SCALE, form_cfg.ROW_SCALE) == (quant in ("e4m3_static", "nvfp4"), quant == "e4m3_row"), form
    assert (cfg.SF_BLOCKS, cfg.SF_K_TILES) == (320, 80)
    assert [kcfg.scale_rows(r) for r in (1, 128, 129, 160, 1024, 8191, 8192)] == [128, 128, 256, 256, 1024, 8192, 8192]
    assert kcfg.MAX_ROWS * max(kcfg.SERVED_HIDDEN) <= kcfg.ROW_ADDRESS_LIMIT
    assert cfg.CTAS_PER_SM == 3, "three 640-thread blocks per SM: one scheduling wave holds 3 x SMs rows"
    assert kcfg.MAX_ROWS > WAVE_ROWS > cfg.CTAS_PER_SM * 212, "1024 rows cross a scheduling wave on a 212-SM part; the row ceiling is many waves"
    for hidden in (256, 2048, 8192):
        wide = replace(cfg, HIDDEN=hidden)
        assert kcfg.validate_cfg(wide).THREADS == hidden // 8 and kcfg.barrier_ledger(wide)["participants"] == 32 * wide.WARPS == wide.THREADS
    # the scale byte position: tiles of 128 rows one after the other, the 128 x 4 atom rule inside a tile
    for row, block, want in (
        (0, 0, 0),
        (0, 5, 513),
        (1, 0, 16),
        (32, 0, 4),
        (127, 3, 31 * 16 + 3 * 4 + 3),
        (128, 0, 80 * 512),
        (129, 7, 80 * 512 + 512 + 16 + 3),
    ):
        assert kcfg.scale_byte_offset(cfg, row, block) == want, (row, block)
    offsets = {kcfg.scale_byte_offset(cfg, r, b) for r in range(256) for b in range(320)}
    assert len(offsets) == 256 * 320 and max(offsets) == 256 * 320 - 1, "the layout is a bijection of (row, block) onto the scale buffer's bytes"


@pytest.mark.host_only_test
def test_form_text_is_compact_unique_and_inside_the_first_100_characters_of_the_symbol():
    """``str(cfg)`` -- the text the DSL appends to the kernel's name -- states the form (width, residual mode, outputs, launch arm,
    the fp32 bits of eps), differs between any two forms and arms, and ends inside the first 100 characters of the symbol.  The eps text is the fp32 value the kernel adds: two eps values that round to one fp32 value are unequal
    configs with one text."""
    texts = {}
    for form in FORMS:
        for arm, arm_id in zip(LAUNCH_ARMS, LAUNCH_ARM_IDS):
            cfg = _cfg(form, arm)
            text = str(cfg)
            texts[(form, arm_id)] = text
            assert len(SYMBOL + text) <= 100, text
            assert re.fullmatch(r"[a-z0-9_]+", text), f"{text!r}: characters the symbol mangling would drop"
            assert "0x" not in text, "a hex run behind 0x would be dropped from the symbol as an address"
    assert len(set(texts.values())) == len(texts) == 63
    assert str(_cfg(eps=1e-5)) != str(_cfg()) and str(replace(_cfg(), HIDDEN=2048)).startswith("h2048_")
    assert kcfg.eps_bits(1e-6) == 0x358637BD
    near = _cfg(eps=1.00000001e-6)  # another double with the same fp32 value: an unequal config and compile key, the same text
    assert near != _cfg() and near.EPS != EPS and kcfg.eps_bits(near.EPS) == kcfg.eps_bits(EPS) and str(near) == str(_cfg())


@pytest.mark.host_only_test
def test_cfg_knobs_validate_by_name():
    """The construction declines, each by name and type, and the twenty-one forms x three launch arms accepted."""
    for form in FORMS:
        for arm in LAUNCH_ARMS:
            cfg = _cfg(form, arm)
            add, store, bf16, quant = FORMS[form]
            want = (add, store, bf16, quant, bool(arm[0]), bool(arm[0]) if arm[1] is None else arm[1])
            assert (cfg.ADD, cfg.STORE_RESIDUAL, cfg.BF16_OUT, cfg.QUANT, cfg.PDL, cfg.PDL_RELEASE) == want
            assert (
                kcfg.validate_cfg(cfg) is cfg and entry.AddNormQuantDecode("cpu", HIDDEN, EPS, pdl=arm[0], pdl_release=arm[1], **form_kwargs(form)).cfg == cfg
            )
    ok = dict(add=True, bf16=True, quant="e4m3_static")
    for hidden in (5120.0, "5120", None, True):
        with pytest.raises(TypeError, match="hidden must be an int"):
            entry.make_cfg(hidden, EPS, **ok)
    for hidden in (0, -256, 100, 5121, 8192 + 256):
        with pytest.raises(ValueError, match="hidden must be a multiple of 256 in 256 .. 8192"):
            entry.make_cfg(hidden, EPS, **ok)
    for hidden in (256, 2048, 4096, 8192):
        with pytest.raises(NotImplementedError, match=f"serves hidden 5120 .validated.; got hidden {hidden}"):
            entry.make_cfg(hidden, EPS, **ok)
    import numpy

    # the decline names the type it got: an fp32 scalar that is not a Python float is declined as its type, never converted
    for eps in (0.0, -1e-6, float("nan"), float("inf"), "1e-6", None, True, 1e-50, 1e39, numpy.float32(1e-6), torch.tensor(1e-6)):
        with pytest.raises(ValueError, match="eps must be a finite positive float") as declined:
            entry.make_cfg(HIDDEN, eps, **ok)
        assert str(declined.value).endswith(f"its fp32 value is the kernel's constant), got {type(eps).__name__} {eps!r}"), str(declined.value)
    assert (
        entry.make_cfg(HIDDEN, numpy.float64(1e-6), **ok).EPS == 1e-6 and entry.make_cfg(HIDDEN, 1, **ok).EPS == 1.0
    ), "a Python float (a subclass too) or int"
    with pytest.raises(ValueError, match="store_residual initializes the residual from x and cannot be combined with add"):
        entry.make_cfg(HIDDEN, EPS, add=True, bf16=True, quant=None, store_residual=True)
    for quant in ("fp8", "e4m3", "e4m3_rows", "NVFP4", 8, ("nvfp4",)):
        with pytest.raises(ValueError, match=r"quant must be None or one of \('e4m3_static', 'nvfp4', 'e4m3_row'\); got "):
            entry.make_cfg(HIDDEN, EPS, add=True, bf16=True, quant=quant)
    with pytest.raises(ValueError, match="the form writes no output"):
        entry.make_cfg(HIDDEN, EPS, add=True, bf16=False, quant=None)
    for pdl in (None, False):
        with pytest.raises(ValueError, match="pdl_release releases dependents after this launch's own wait and needs pdl=True"):
            entry.make_cfg(HIDDEN, EPS, pdl=pdl, pdl_release=True, **ok)
    for name in ("add", "bf16", "store_residual"):
        for bad in (1, 0, None, "True"):
            with pytest.raises(TypeError, match=f"{name} must be a bool"):
                entry.make_cfg(HIDDEN, EPS, **{**dict(ok, store_residual=False), name: bad})
    for name in ("pdl", "pdl_release"):
        for bad in (1, 0, "True"):
            with pytest.raises(TypeError, match=f"{name} must be a bool or None"):
                entry.make_cfg(HIDDEN, EPS, **{**ok, name: bad})
    with pytest.raises(TypeError, match="cfg must be an add_norm_quant_decode_config.Cfg"):
        kcfg.validate_cfg(dict(HIDDEN=5120))
    # a config built by hand passes the same gates as the constructor's (the kernel is traced from a validated config only)
    for field, name in (("ADD", "add"), ("STORE_RESIDUAL", "store_residual"), ("BF16_OUT", "bf16"), ("PDL", "pdl"), ("PDL_RELEASE", "pdl_release")):
        with pytest.raises(TypeError, match=f"{name} must be a bool, got int"):
            kcfg.validate_cfg(replace(_cfg(), **{field: 1}))
    with pytest.raises(ValueError, match="pdl_release releases dependents"):
        kcfg.validate_cfg(replace(_cfg(), PDL_RELEASE=True))
    # add, bf16 and quant are REQUIRED keywords: the forms are peers, none is a default
    for missing in ("add", "bf16", "quant"):
        with pytest.raises(TypeError, match=missing):
            entry.AddNormQuantDecode("cpu", HIDDEN, EPS, **{k: v for k, v in ok.items() if k != missing})
    with pytest.raises(TypeError):
        entry.AddNormQuantDecode("cpu", HIDDEN, EPS, True, True, None)  # everything behind eps is keyword-only


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the binding checks (CPU tensors)
# ---------------------------------------------------------------------------------------------------------------------------
def _host_operands(form, rows=3, hidden=HIDDEN, own=True, extra_rows=0):
    """The served operand set of a form on the host: ``dict(x, residual, weight, scale[, out, codes, scales])`` -- ``None`` exactly
    where the form has no such operand; with ``own`` the caller-owned outputs too."""
    add, store, bf16, quant = FORMS[form]
    ops = dict(
        x=torch.zeros(rows, hidden, dtype=BF16),
        residual=torch.zeros(rows + extra_rows, hidden, dtype=BF16) if (add or store) else None,
        weight=torch.zeros(hidden, dtype=BF16),
        scale=torch.ones(1, dtype=torch.float32) if quant in ("e4m3_static", "nvfp4") else None,
    )
    if own:
        ops["out"] = torch.zeros(rows + extra_rows, hidden, dtype=BF16) if bf16 else None
        ops["codes"] = ops["scales"] = None
        if quant == "nvfp4":
            ops["codes"] = torch.zeros(rows + extra_rows, hidden // 2, dtype=U8)
            ops["scales"] = torch.zeros(kcfg.scale_rows(rows) + (128 if extra_rows else 0), hidden // 16, dtype=E4M3)
        elif quant is not None:
            ops["codes"] = torch.zeros(rows + extra_rows, hidden, dtype=E4M3)
        if quant == "e4m3_row":
            ops["scales"] = torch.zeros(rows + extra_rows, 1, dtype=torch.float32)
    return ops


def _check(form, ops, **kw):
    return entry.check_support(_cfg(form), ops["x"], ops["residual"], ops["weight"], ops["scale"], ops.get("out"), ops.get("codes"), ops.get("scales"), **kw)


@pytest.mark.host_only_test
@pytest.mark.parametrize("form", sorted(FORMS))
def test_served_operands_pass_the_host_checks(form):
    """Every form at 1 row and at the row ceiling, entry-owned-shaped (no output given) and caller-owned operands (exact and taller),
    a 0-d and a ``[1]`` scale, a ``[hidden]`` and a ``[1, hidden]`` weight: the host checks return the row count."""
    for rows in (1, kcfg.MAX_ROWS):
        for own, extra in ((False, 0), (True, 0), (True, 5)):
            ops = _host_operands(form, rows, own=own, extra_rows=extra)
            for cc in ((10, 0), (10, 3), (10, 7)):
                assert _check(form, ops, device_cc=cc) == rows
            assert (
                entry.check_binding(_cfg(form), ops["x"], ops["residual"], ops["weight"], ops["scale"], ops.get("out"), ops.get("codes"), ops.get("scales"))
                == rows
            )
    ops = _host_operands(form, 2)
    ops["weight"] = ops["weight"].reshape(1, HIDDEN)
    if ops["scale"] is not None:
        ops["scale"] = torch.tensor(1.0)
    assert _check(form, ops, device_cc=(10, 0)) == 2


def _misaligned(dtype, shape):
    """A contiguous CPU tensor of ``shape`` whose first byte sits one ELEMENT (one byte for uint8-backed E4M3, two for bf16, four
    for fp32) past a 16-byte aligned address."""
    n = 1
    for d in shape:
        n *= d
    if dtype == E4M3:
        return torch.zeros(n + 16, dtype=U8)[1 : 1 + n].view(E4M3).view(*shape)
    return torch.zeros(n + 16, dtype=dtype)[1 : 1 + n].view(*shape)


def _misaligned_scale():
    """One fp32 element at an address that is not a multiple of 4 (a byte buffer read at an odd offset)."""
    buf = bytearray(64)
    base = torch.frombuffer(buf, dtype=U8).data_ptr()
    return torch.frombuffer(buf, dtype=torch.float32, count=1, offset=1 + (-base) % 4)  # address % 4 == 1


def _mutations():
    """``name -> (form, mutate(ops), exception, message token)``: one served operand set with ONE thing wrong."""

    def put(key, make):
        def mutate(ops):
            ops[key] = make(ops)

        return mutate

    rows = 3
    cases = {}
    for key in ("x", "residual", "weight", "scale", "out", "codes"):
        cases[f"{key}-not-a-tensor"] = ("add-bf16-e4m3", put(key, lambda ops: [1.0]), TypeError, f"{key} must be a torch.Tensor, got list")
    cases["scales-not-a-tensor"] = ("add-nvfp4", put("scales", lambda ops: 3), TypeError, "scales must be a torch.Tensor, got int")
    cases["x-missing"] = ("add-bf16", put("x", lambda ops: None), TypeError, "x must be a torch.Tensor, got NoneType")
    cases["weight-missing"] = ("add-bf16", put("weight", lambda ops: None), TypeError, "weight must be a torch.Tensor, got NoneType")
    for key in ("x", "residual", "weight", "out"):
        cases[f"{key}-dtype"] = (
            "add-bf16-e4m3",
            put(key, lambda ops, key=key: ops[key].float()),
            TypeError,
            f"{key} must be torch.bfloat16 .kernel-native; callers convert., got torch.float32",
        )
    cases["scale-dtype"] = ("add-bf16-e4m3", put("scale", lambda ops: ops["scale"].double()), TypeError, "scale must be torch.float32")
    cases["codes-dtype-e4m3"] = ("add-e4m3", put("codes", lambda ops: ops["codes"].view(U8)), TypeError, "codes must be torch.float8_e4m3fn")
    cases["codes-dtype-nvfp4"] = ("add-nvfp4", put("codes", lambda ops: ops["codes"].view(E4M3)), TypeError, "codes must be torch.uint8")
    cases["scales-dtype"] = ("add-nvfp4", put("scales", lambda ops: ops["scales"].view(U8)), TypeError, "scales must be torch.float8_e4m3fn")
    cases["x-3d"] = (
        "add-bf16",
        put("x", lambda ops: ops["x"].reshape(1, rows, HIDDEN)),
        ValueError,
        r"x must be \[rows, 5120\] with at least one row; got \(1, 3, 5120\)",
    )
    cases["x-width"] = ("none-bf16", put("x", lambda ops: torch.zeros(rows, 2048, dtype=BF16)), ValueError, r"x must be \[rows, 5120\]")
    cases["x-zero-rows"] = ("none-bf16", put("x", lambda ops: torch.zeros(0, HIDDEN, dtype=BF16)), ValueError, "with at least one row")
    cases["rows-above-the-ceiling"] = (
        "none-bf16",
        lambda ops: ops.update(x=torch.zeros(kcfg.MAX_ROWS + 1, HIDDEN, dtype=BF16), out=torch.zeros(kcfg.MAX_ROWS + 1, HIDDEN, dtype=BF16)),
        NotImplementedError,
        "serves at most 8192 rows per call; got 8193",
    )
    cases["residual-missing-add"] = ("add-bf16", put("residual", lambda ops: None), ValueError, "residual is required by this form")
    cases["residual-missing-store"] = ("store-e4m3", put("residual", lambda ops: None), ValueError, "residual is required by this form")
    cases["residual-given-none-mode"] = (
        "none-bf16",
        put("residual", lambda ops: torch.zeros(rows, HIDDEN, dtype=BF16)),
        ValueError,
        "residual was given but the entry was built without add or store_residual; pass None",
    )
    cases["scale-missing"] = ("add-e4m3", put("scale", lambda ops: None), ValueError, "scale is required by quant='e4m3_static'")
    cases["scale-missing-nvfp4"] = ("add-nvfp4", put("scale", lambda ops: None), ValueError, "scale is required by quant='nvfp4'")
    cases["scale-given-bf16-only"] = (
        "add-bf16",
        put("scale", lambda ops: torch.ones(1)),
        ValueError,
        "scale was given but the entry writes no codes; pass None",
    )
    cases["out-given-no-bf16"] = (
        "add-e4m3",
        put("out", lambda ops: torch.zeros(rows, HIDDEN, dtype=BF16)),
        ValueError,
        "out was given but the form does not write it",
    )
    cases["codes-given-bf16-only"] = (
        "add-bf16",
        put("codes", lambda ops: torch.zeros(rows, HIDDEN, dtype=E4M3)),
        ValueError,
        "codes was given but the form does not write it",
    )
    cases["scales-given-e4m3"] = (
        "add-e4m3",
        put("scales", lambda ops: torch.zeros(128, 320, dtype=E4M3)),
        ValueError,
        "scales was given but the form does not write it",
    )
    cases["residual-short"] = (
        "add-bf16",
        put("residual", lambda ops: torch.zeros(rows - 1, HIDDEN, dtype=BF16)),
        ValueError,
        r"residual must be \[>= 3, 5120\]; got \(2, 5120\)",
    )
    cases["weight-shape"] = (
        "add-bf16",
        put("weight", lambda ops: torch.zeros(2, HIDDEN, dtype=BF16)),
        ValueError,
        r"weight must be \[5120\] or \[1, 5120\]; got \(2, 5120\)",
    )
    cases["weight-short"] = ("add-bf16", put("weight", lambda ops: torch.zeros(HIDDEN - 8, dtype=BF16)), ValueError, r"weight must be \[5120\] or \[1, 5120\]")
    cases["scale-two-elements"] = (
        "add-e4m3",
        put("scale", lambda ops: torch.ones(2)),
        ValueError,
        r"scale must be one fp32 element .0-d or \[1\].; got \(2,\)",
    )
    cases["out-short"] = ("add-bf16", put("out", lambda ops: torch.zeros(rows - 1, HIDDEN, dtype=BF16)), ValueError, r"out must be \[>= 3, 5120\]")
    cases["codes-width-nvfp4"] = (
        "add-nvfp4",
        put("codes", lambda ops: torch.zeros(rows, HIDDEN, dtype=U8)),
        ValueError,
        r"codes must be \[>= 3, 2560\]; got \(3, 5120\)",
    )
    cases["codes-width-e4m3"] = ("add-e4m3", put("codes", lambda ops: torch.zeros(rows, HIDDEN // 2, dtype=E4M3)), ValueError, r"codes must be \[>= 3, 5120\]")
    cases["scales-short"] = (
        "add-nvfp4",
        put("scales", lambda ops: torch.zeros(rows, 320, dtype=E4M3)),
        ValueError,
        r"scales must be \[>= 128, 320\]; got \(3, 320\)",
    )
    cases["scales-width"] = ("add-nvfp4", put("scales", lambda ops: torch.zeros(128, 640, dtype=E4M3)), ValueError, r"scales must be \[>= 128, 320\]")
    cases["x-not-contiguous"] = (
        "none-bf16",
        put("x", lambda ops: torch.zeros(rows, 2 * HIDDEN, dtype=BF16)[:, ::2]),
        NotImplementedError,
        r"needs x contiguous .*got strides \(10240, 2\)",
    )
    cases["out-not-contiguous"] = (
        "none-bf16",
        put("out", lambda ops: torch.zeros(2 * rows, HIDDEN, dtype=BF16)[::2]),
        NotImplementedError,
        "needs out contiguous",
    )
    cases["residual-not-contiguous"] = (
        "add-bf16",
        put("residual", lambda ops: torch.zeros(HIDDEN, rows, dtype=BF16).t()),
        NotImplementedError,
        "needs residual contiguous",
    )
    for key in ("x", "residual", "weight", "out"):
        shape = (HIDDEN,) if key == "weight" else (rows, HIDDEN)
        cases[f"{key}-misaligned"] = (
            "add-bf16",
            put(key, lambda ops, shape=shape: _misaligned(BF16, shape)),
            ValueError,
            f"{key} must start at a 16-byte aligned address for its 128-bit loads / stores, got data_ptr % 16 = 2",
        )
    cases["codes-misaligned"] = (
        "add-e4m3",
        put("codes", lambda ops: _misaligned(E4M3, (rows, HIDDEN))),
        ValueError,
        "codes must start at a 16-byte aligned address .the alignment every multi-element operand is bound with; "
        "the kernel stores codes as bytes, NVFP4 codes as 32-bit words., got data_ptr % 16 = 1",
    )
    cases["scales-misaligned"] = (
        "add-nvfp4",
        put("scales", lambda ops: _misaligned(E4M3, (128, 320))),
        ValueError,
        "scales must start at a 16-byte aligned address .the alignment every multi-element operand is bound with; "
        "the kernel stores scales as bytes., got data_ptr % 16 = 1",
    )
    cases["scale-misaligned"] = (
        "add-e4m3",
        put("scale", lambda ops: _misaligned_scale()),
        ValueError,
        "scale must start at a 4-byte aligned address for its 32-bit load, got data_ptr % 4 = 1",
    )
    cases["residual-is-x"] = ("add-bf16", put("residual", lambda ops: ops["x"]), ValueError, "residual must not overlap x")
    cases["out-is-x"] = ("none-bf16", put("out", lambda ops: ops["x"]), ValueError, "out must not overlap x")
    cases["out-is-residual"] = ("add-bf16", put("out", lambda ops: ops["residual"]), ValueError, "residual must not overlap out")
    cases["out-holds-weight"] = ("none-bf16", put("weight", lambda ops: ops["out"][1]), ValueError, "out must not overlap weight")
    cases["codes-hold-scale"] = (
        "none-e4m3",
        put("scale", lambda ops: ops["codes"].view(U8).reshape(-1)[16:20].view(torch.float32)),
        ValueError,
        "codes must not overlap scale",
    )
    cases["codes-not-contiguous"] = ("none-nvfp4", put("codes", lambda ops: ops["x"].view(U8)[:, : HIDDEN // 2]), NotImplementedError, "needs codes contiguous")
    cases["codes-alias-x-bytes"] = (
        "none-e4m3",
        put("codes", lambda ops: ops["x"].view(U8).reshape(-1)[: rows * HIDDEN].view(E4M3).view(rows, HIDDEN)),
        ValueError,
        "codes must not overlap x",
    )
    cases["control-a-fresh-disjoint-out-stays-served"] = (
        "none-bf16-nvfp4",
        put("out", lambda ops: torch.zeros(128 * 320 // 2 + rows * HIDDEN, dtype=BF16)[: rows * HIDDEN].view(rows, HIDDEN)),
        None,
        None,
    )
    # the row form: no input scale; E4M3 codes of the full width; one fp32 scale per row, [>= rows, 1], bound as bytes at 16-byte alignment
    row, row_bf16 = "add-e4m3_row", "add-bf16-e4m3_row"
    f32 = torch.float32
    cases["row-scale-given"] = (
        row,
        put("scale", lambda ops: torch.ones(1)),
        ValueError,
        "scale was given but quant='e4m3_row' forms the scale from the row; pass None",
    )
    cases["row-scales-not-a-tensor"] = (row, put("scales", lambda ops: 3), TypeError, "scales must be a torch.Tensor, got int")
    cases["row-scales-of-the-nvfp4-kind"] = (
        row,
        put("scales", lambda ops: torch.zeros(128, 320, dtype=E4M3)),
        TypeError,
        "scales must be torch.float32 .kernel-native; callers convert., got torch.float8_e4m3fn",
    )
    cases["nvfp4-scales-of-the-row-kind"] = (
        "add-nvfp4",
        put("scales", lambda ops: torch.zeros(rows, 1, dtype=f32)),
        TypeError,
        "scales must be torch.float8_e4m3fn .kernel-native; callers convert., got torch.float32",
    )
    cases["row-scales-double"] = (row, put("scales", lambda ops: ops["scales"].double()), TypeError, "scales must be torch.float32")
    cases["row-scales-two-columns"] = (row, put("scales", lambda ops: torch.zeros(rows, 2, dtype=f32)), ValueError, r"scales must be \[>= 3, 1\]; got \(3, 2\)")
    cases["row-scales-1d"] = (row, put("scales", lambda ops: torch.zeros(rows, dtype=f32)), ValueError, r"scales must be \[>= 3, 1\]; got \(3,\)")
    cases["row-scales-short"] = (row, put("scales", lambda ops: torch.zeros(rows - 1, 1, dtype=f32)), ValueError, r"scales must be \[>= 3, 1\]; got \(2, 1\)")
    cases["row-scales-misaligned"] = (
        row,
        put("scales", lambda ops: _misaligned(f32, (rows, 1))),
        ValueError,
        "scales must start at a 16-byte aligned address .the alignment every multi-element operand is bound with; "
        "the kernel stores each row scale as one 32-bit word., got data_ptr % 16 = 4",
    )
    cases["row-scales-not-contiguous"] = (
        row,
        put("scales", lambda ops: torch.zeros(2 * rows, 1, dtype=f32)[::2]),
        NotImplementedError,
        "needs scales contiguous",
    )
    inside = lambda t: t.view(U8).reshape(-1)[: 4 * rows].view(f32).view(rows, 1)  # noqa: E731  (row scales laid over an operand's first bytes)
    cases["row-scales-alias-x-bytes"] = (row, put("scales", lambda ops: inside(ops["x"])), ValueError, "scales must not overlap x")
    cases["row-scales-alias-weight-bytes"] = (row, put("scales", lambda ops: inside(ops["weight"])), ValueError, "scales must not overlap weight")
    cases["row-scales-alias-residual-bytes"] = (row, put("scales", lambda ops: inside(ops["residual"])), ValueError, "residual must not overlap scales")
    cases["row-scales-alias-codes-bytes"] = (row, put("scales", lambda ops: inside(ops["codes"])), ValueError, "codes must not overlap scales")
    cases["row-scales-alias-out-bytes"] = (row_bf16, put("scales", lambda ops: inside(ops["out"])), ValueError, "out must not overlap scales")
    cases["row-codes-misaligned"] = (
        row,
        put("codes", lambda ops: _misaligned(E4M3, (rows, HIDDEN))),
        ValueError,
        "codes must start at a 16-byte aligned address .the alignment every multi-element operand is bound with; "
        "the kernel stores the row form's codes as 64-bit words., got data_ptr % 16 = 1",
    )
    cases["row-codes-of-the-nvfp4-kind"] = (row, put("codes", lambda ops: ops["codes"].view(U8)), TypeError, "codes must be torch.float8_e4m3fn")
    cases["row-codes-width"] = (
        row,
        put("codes", lambda ops: torch.zeros(rows, HIDDEN // 2, dtype=E4M3)),
        ValueError,
        r"codes must be \[>= 3, 5120\]; got \(3, 2560\)",
    )
    cases["row-scales-given-static"] = (
        "add-e4m3",
        put("scales", lambda ops: torch.zeros(rows, 1, dtype=f32)),
        ValueError,
        "scales was given but the form does not write it",
    )
    cases["control-row-scales-taller-than-the-call-stay-served"] = (row_bf16, put("scales", lambda ops: torch.zeros(rows + 5, 1, dtype=f32)), None, None)
    return cases


@pytest.mark.host_only_test
@pytest.mark.parametrize("name", sorted(_mutations()))
def test_typed_declines_name_the_operand(name):
    """Every binding decline, by exception type and by the operand's name: a missing or an unserved operand (both directions), a
    non-tensor, a dtype, a shape, a row count above the ceiling, a non-contiguous operand, a misaligned address (16 bytes; ``scale``
    4), and a written operand that overlaps another operand (``x``, ``weight`` and ``scale`` included).  The row form's own: a
    given ``scale``, row scales of another dtype, shape, alignment or layout, or laid over another operand, and each form's
    ``scales`` handed to the other form."""
    form, mutate, exc, token = _mutations()[name]
    ops = _host_operands(form)
    assert _check(form, ops, device_cc=(10, 0)) == 3, "the unmutated set is served"
    mutate(ops)
    if exc is None:  # the control: a fresh, disjoint operand of the right shape stays served
        assert _check(form, ops, device_cc=(10, 0)) == 3
        return
    with pytest.raises(exc, match=token):
        _check(form, ops, device_cc=(10, 0))


def _bind(form, ops):
    return entry.check_binding(_cfg(form), ops["x"], ops["residual"], ops["weight"], ops["scale"], ops.get("out"), ops.get("codes"), ops.get("scales"))


def _one_row_complex_scales():
    """One complex64 element ``[1, 1]`` whose IMAGINARY part starts at a 16-byte aligned address (a byte buffer read at an offset): the
    fp32 view of that part has the shape and the alignment of the row form's ``scales`` at one row."""
    buf = bytearray(64)
    base = torch.frombuffer(buf, dtype=U8).data_ptr()
    return torch.frombuffer(buf, dtype=torch.complex64, count=1, offset=(12 - base) % 16).reshape(1, 1)  # imaginary part: address % 16 == 0


#: ``(form, operand)``: every operand the binding takes an address of, in the four operand sets -- the bf16 output alone, the static
#: FP8 form (the fp32 ``scale``, E4M3 ``codes``), NVFP4 (uint8 ``codes``, E4M3 block ``scales``) and the row form (fp32 row ``scales``)
_LAZY_NEGATIVE_CASES = tuple(
    (form, name) for form in ("add-bf16", "add-e4m3", "add-nvfp4", "add-e4m3_row") for name, t in _host_operands(form, 1).items() if t is not None
)


@pytest.mark.host_only_test
@pytest.mark.parametrize("form, name", _LAZY_NEGATIVE_CASES, ids=[f"{form}-{name}" for form, name in _LAZY_NEGATIVE_CASES])
def test_declines_a_view_whose_lazy_negative_bit_is_set(form, name):
    """A launch reads and writes the bytes at an operand's address, and the values of a view with torch's lazy negative bit are the
    NEGATION of those bytes: the kernel would read the opposite sign of such an input, and the caller would read the opposite sign of
    what the launch stored into such an output.  Every operand a form takes an address of declines the view by name, in front of the
    compile, the allocation and the launch; the tensor of the same address, shape, strides and dtype without the bit is served, and so
    is the view resolved to a tensor of its own.  The fp32 operands are the view a public operation returns -- ``.imag`` of a
    conjugated complex tensor: the static ``scale``, and the row form's ``scales`` at one row; no complex dtype has bf16, E4M3 or
    uint8 parts, so the other operands take the bit from the view operation behind it."""
    row_scales = name == "scales" and FORMS[form][3] == "e4m3_row"
    rows = 1 if row_scales else 3
    ops = _host_operands(form, rows)
    if name == "scale" or row_scales:
        z = _one_row_complex_scales() if row_scales else torch.ones(1, dtype=torch.complex64)
        plain, lazy = torch.view_as_real(z)[..., 1], z.conj().imag
    else:
        plain = ops[name]
        lazy = torch._neg_view(plain)
    assert lazy.is_neg() and not lazy.is_conj() and not plain.is_neg() and lazy.is_contiguous()
    assert (lazy.data_ptr(), lazy.dtype, lazy.shape, lazy.stride()) == (plain.data_ptr(), plain.dtype, plain.shape, plain.stride())
    served, declined = dict(ops, **{name: plain}), dict(ops, **{name: lazy})
    assert _bind(form, served) == rows and _check(form, served, device_cc=(10, 0)) == rows, "the same bytes without the bit"
    if plain.dtype in (BF16, F32):  # torch does not negate E4M3 (a view of it with the bit cannot be read back), and uint8 has no sign
        plain.fill_(0.5)
        assert torch.equal(lazy.float(), -plain.float()), "the view's values are the negation of the stored ones"
        resolved = lazy.resolve_neg()
        assert not resolved.is_neg() and _bind(form, dict(ops, **{name: resolved})) == rows, "the view resolved to a tensor of its own"
    pattern = f"needs {name} without the lazy negative bit"
    with pytest.raises(NotImplementedError, match=pattern):
        _bind(form, declined)
    with pytest.raises(NotImplementedError, match=pattern):
        _check(form, declined, device_cc=(10, 0))
    if row_scales:  # the view as torch allocates it, its imaginary part four bytes past an aligned address: the bit is declined first
        with pytest.raises(NotImplementedError, match=pattern):
            _bind(form, dict(ops, scales=torch.ones((1, 1), dtype=torch.complex64).conj().imag))
    k = make_entry("cpu", form)
    with pytest.raises(NotImplementedError, match=pattern):
        k(**declined)
    assert not k.compiled and not k.buffers and not k._buffer_views, "declined in front of the compile, the allocation and the launch"
    with pytest.raises(NotImplementedError, match="serves CUDA devices only"):  # the checks passed: the next gate is the device's
        k(**served)


@pytest.mark.host_only_test
def test_binding_check_requires_every_operand_on_the_given_device():
    ops = _host_operands("add-bf16-e4m3")
    cfg = _cfg("add-bf16-e4m3")
    with pytest.raises(ValueError, match=r"every operand must live on one device, the entry's \(cuda:1\); x is on cpu"):
        entry.check_binding(cfg, ops["x"], ops["residual"], ops["weight"], ops["scale"], device="cuda:1")
    assert entry.check_binding(cfg, ops["x"], ops["residual"], ops["weight"], ops["scale"], device="cpu") == 3


def _intercepted_entry(monkeypatch, form):
    """A CPU entry whose launch is INTERCEPTED on the host: a recording stand-in sits in the entry's compile cache (nothing is
    compiled, no kernel runs), an operand's view is the tensor itself and the launch stream is a stand-in.  Returns the entry and the
    list of intercepted launches, each the seven operands as the launch binds them (``None`` where the form has none)."""
    from types import SimpleNamespace

    k = make_entry("cpu", form)
    launches = []
    k.compiled[k.key()] = lambda *args: launches.append(args[:7])
    monkeypatch.setattr(entry, "_flat", lambda t: t)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: SimpleNamespace(cuda_stream=0))
    return k, launches


def _returned_output_cases():
    """``name -> (form, rows, mutate(ops, k), overlap)``: a served call that passes no output -- so its launch writes the entry's own
    buffers of the row count -- with ONE thing changed.  ``k.outputs(rows)`` is what an earlier call of that row count returned.
    ``overlap`` is ``(the entry-owned output, the operand that overlaps it)``; ``None`` marks a control that stays served."""
    half = HIDDEN // 2
    return {
        "residual-is-the-returned-out": ("add-bf16", 1, lambda ops, k: ops.update(residual=k.outputs(1)["out"]), ("out", "residual")),
        "residual-is-the-returned-out-beside-caller-owned-codes": (
            "add-bf16-e4m3",
            3,
            lambda ops, k: ops.update(residual=k.outputs(3)["out"], codes=torch.zeros(3, HIDDEN, dtype=E4M3)),
            ("out", "residual"),
        ),
        "x-is-the-returned-out": ("none-bf16", 3, lambda ops, k: ops.update(x=k.outputs(3)["out"]), ("out", "x")),
        "weight-is-a-row-of-the-returned-out": ("none-bf16", 3, lambda ops, k: ops.update(weight=k.outputs(3)["out"][1]), ("out", "weight")),
        "scale-is-inside-the-returned-codes": (
            "none-e4m3",
            3,
            lambda ops, k: ops.update(scale=k.outputs(3)["codes"].view(U8).reshape(-1)[16:20].view(torch.float32)),
            ("codes", "scale"),
        ),
        "caller-owned-codes-are-inside-the-returned-scales": (
            "none-nvfp4",
            3,
            lambda ops, k: ops.update(codes=k.outputs(3)["scales"].view(U8).reshape(-1)[: 3 * half].view(3, half)),
            ("scales", "codes"),
        ),
        "weight-is-inside-the-returned-row-codes": (
            "none-e4m3_row",
            3,
            lambda ops, k: ops.update(weight=k.outputs(3)["codes"].view(U8).reshape(-1)[: 2 * HIDDEN].view(BF16)),
            ("codes", "weight"),
        ),
        "caller-owned-row-scales-are-inside-the-returned-codes": (
            "none-e4m3_row",
            3,
            lambda ops, k: ops.update(scales=k.outputs(3)["codes"].view(U8).reshape(-1)[:12].view(torch.float32).view(3, 1)),
            ("codes", "scales"),
        ),
        # controls: the check is on the bytes a launch touches, not on whose tensor an operand is
        "control-the-first-call-of-a-row-count-of-the-row-form": ("add-bf16-e4m3_row", 3, lambda ops, k: None, None),
        "control-a-returned-out-of-another-row-count-as-the-residual": ("add-bf16", 2, lambda ops, k: ops.update(residual=k.outputs(4)["out"]), None),
        "control-the-returned-out-as-the-residual-with-a-caller-owned-out": (
            "add-bf16",
            1,
            lambda ops, k: ops.update(residual=k.outputs(1)["out"], out=torch.zeros(1, HIDDEN, dtype=BF16)),
            None,
        ),
        "control-the-returned-out-passed-as-the-out": ("add-bf16", 3, lambda ops, k: ops.update(out=k.outputs(3)["out"]), None),
        "control-the-first-call-of-a-row-count": ("add-bf16-nvfp4", 3, lambda ops, k: None, None),
    }


@pytest.mark.host_only_test
@pytest.mark.parametrize("name", sorted(_returned_output_cases()))
def test_declines_an_operand_that_overlaps_an_entry_owned_output(name, monkeypatch):
    """An output the caller does not pass is the entry's buffer of the row count, and it is an operand of the launch like a passed
    one: a call whose input -- or whose passed output -- overlaps it is declined by name (``ValueError``) BEFORE the launch.  The
    tensor an earlier call returned, passed back as the residual, as ``x``, as the weight or holding the scale, would otherwise be
    read and written by one launch.  The launch is intercepted (a stand-in in the compile cache), so an alias never reaches a
    kernel: a declined call launches nothing and allocates nothing.  The controls stay served and reach the launch with the entry's
    buffers bound: an output of ANOTHER row count as the residual (the entry's tensor, other bytes), the returned output beside a
    caller-owned ``out``, the entry's buffer passed as ``out``, and a row count's first call (its buffers do not exist yet: what the
    call allocates is fresh memory)."""
    form, rows, mutate, overlap = _returned_output_cases()[name]
    k, launches = _intercepted_entry(monkeypatch, form)
    ops = _host_operands(form, rows, own=False)
    mutate(ops, k)
    call = lambda: k(ops["x"], ops["residual"], ops["weight"], ops["scale"], ops.get("out"), ops.get("codes"), ops.get("scales"))  # noqa: E731
    buffers = lambda: {r: {slot: id(t) for slot, t in bufs.items()} for r, bufs in k.buffers.items()}  # noqa: E731
    before = buffers()
    if overlap is not None:
        slot, other = overlap
        assert rows in before, "the case takes its operand from the entry's buffers of the call's row count"
        with pytest.raises(ValueError, match=f"the entry-owned {slot} must not overlap {other} ") as declined:
            call()
        assert f"pass a caller-owned {slot}" in str(declined.value), "the decline names the way out"
        assert launches == [], "a declined call launches nothing"
        assert buffers() == before and not k._buffer_views, "a declined call allocates nothing"
        return
    pytest.importorskip("cutlass")  # behind the checks a served call builds the launch's row count and stream with the DSL's types
    result = dict(zip(entry.OUTPUT_SLOTS, call()))
    assert len(launches) == 1, "a served call launches once"
    owned = k.outputs(rows)
    bound = dict(zip(("x", "residual", "weight", "scale", *entry.OUTPUT_SLOTS), launches[0]))
    for slot in entry.produced_slots(k.cfg):
        want = ops.get(slot) if ops.get(slot) is not None else owned[slot]
        assert result[slot] is want and bound[slot].data_ptr() == want.data_ptr(), f"{slot}: the launch writes the caller's tensor, else the entry's"
    assert bound["x"] is ops["x"] and bound["residual"] is ops["residual"]


def _transposed_row_scales(rows, device="cpu", word=0):
    """Row scales laid out as the transpose of a ``[1, rows]`` fp32 tensor, every 32-bit word ``word``: ``[rows, 1]`` with strides
    ``(1, rows)`` -- contiguous (a dimension of one element has no stride to compare) and 16-byte aligned like any fresh tensor,
    with a LAST stride that is not one."""
    return torch.full((1, rows), word, dtype=I32, device=device).view(torch.float32).T


#: ``name -> (rows of the call, make())``: caller-owned row scales that are contiguous with a last stride other than one
_ROW_SCALE_LAYOUTS = {
    "transposed": (3, lambda: _transposed_row_scales(3)),
    "transposed-and-taller-than-the-call": (3, lambda: _transposed_row_scales(8)),
    "one-row-cut-from-a-transposed-tensor": (1, lambda: _transposed_row_scales(8)[:1]),
}


@pytest.mark.host_only_test
@pytest.mark.parametrize("layout", sorted(_ROW_SCALE_LAYOUTS))
def test_caller_owned_row_scales_bind_as_the_callers_bytes_whatever_their_last_stride(layout, monkeypatch):
    """A contiguous ``[rows, 1]`` tensor can carry any LAST stride -- torch compares no stride of a dimension of one element -- so
    the transpose of a ``[1, rows]`` tensor (strides ``(1, rows)``) is a served ``scales`` of the row form: of the shape,
    contiguous, aligned.  The binding accepts it, and the launch (intercepted on the host: no kernel runs) is handed the
    caller's own bytes -- four per row, flat, at the caller's address, without a copy: bytes written through the bound view are
    read back in the caller's tensor, a value the caller stores is read through the bound view, and the call returns the
    caller's tensor as given."""
    rows, make = _ROW_SCALE_LAYOUTS[layout]
    mine = make()
    assert mine.is_contiguous() and mine.stride(-1) != 1 and mine.data_ptr() % entry.ALIGN_BYTES == 0 and tuple(mine.shape) == (mine.numel(), 1)
    form = "none-e4m3_row"
    ops = dict(_host_operands(form, rows, own=False), scales=mine)
    assert _bind(form, ops) == rows and _check(form, ops, device_cc=(10, 0)) == rows, "the binding accepts the layout"
    k, launches = _intercepted_entry(monkeypatch, form)
    pytest.importorskip("cutlass")  # behind the checks a served call builds the launch's row count and stream with the DSL's types
    _, codes, scales = k(ops["x"], None, ops["weight"], None, scales=mine)
    assert scales is mine and codes is k.outputs(rows)["codes"], "the caller's tensor comes back as given, beside the entry's codes"
    assert len(launches) == 1, "a served call launches once"
    bound = launches[0][6]
    assert (bound.dtype, tuple(bound.shape), tuple(bound.stride())) == (U8, (kcfg.ROW_SCALE_BYTES * mine.numel(),), (1,)), "four bytes per row, flat"
    assert bound.data_ptr() == mine.data_ptr() and bound.untyped_storage().data_ptr() == mine.untyped_storage().data_ptr(), "the caller's bytes: no copy"
    words = torch.arange(1, mine.numel() + 1, dtype=I32) * 0x01020304
    bound.copy_(words.view(U8))
    assert torch.equal(mine.view(I32)[:, 0], words), "bytes written through the bound view are the caller's row scales"
    mine[rows - 1, 0] = 2.5
    first = kcfg.ROW_SCALE_BYTES * (rows - 1)
    assert torch.equal(bound[first : first + kcfg.ROW_SCALE_BYTES], torch.tensor([2.5]).view(U8)), "a value the caller stores is read through the bound view"


@pytest.mark.host_only_test
def test_compile_and_outputs_decline_a_bad_row_count():
    """``compile(rows)`` and ``outputs(rows)``: a row count that is not an ``int`` (``TypeError``), below one (``ValueError``), above
    the ceiling (``NotImplementedError``) -- before any device work; ``compile()`` on an entry whose device is not CUDA is the typed
    decline of the device."""
    k = make_entry("cpu", "add-bf16-nvfp4")
    for method in (k.compile, k.outputs):
        for rows in (1.0, "1", True):
            with pytest.raises(TypeError, match="rows must be an int"):
                method(rows)
        for rows in (0, -3):
            with pytest.raises(ValueError, match="rows must be at least 1"):
                method(rows)
        with pytest.raises(NotImplementedError, match="serves at most 8192 rows per call; got 8193"):
            method(kcfg.MAX_ROWS + 1)
    with pytest.raises(TypeError, match="rows must be an int"):
        k.outputs(None)
    for rows in (None, 3):
        with pytest.raises(NotImplementedError, match="serves CUDA devices only; the entry's device is cpu"):
            k.compile(rows)
    assert not k.compiled and not k.buffers, "a declined compile allocates nothing"
    ops = _host_operands("add-bf16-nvfp4", own=False)
    with pytest.raises(NotImplementedError, match="serves CUDA devices only"):
        k(ops["x"], ops["residual"], ops["weight"], ops["scale"])


@pytest.mark.host_only_test
def test_outputs_records_the_initialization_before_the_set_is_published(monkeypatch):
    """The record of a set's initialization, on stand-ins (no device): the three tensors are allocated, ``scales`` zero-filled,
    and only THEN the event is recorded on the stream that is current at that moment -- with the byte range of EVERY tensor
    of the set, and BEFORE the set is in the entry's table (a host thread that finds the tensors finds the record).  A second
    ``outputs`` of the row count allocates and records nothing and returns a COPY of the entry's table over the same tensors.
    The records are the device's, one object for every entry and for a copy of an entry."""
    s = stand_ins(monkeypatch)
    dev = torch.device("cuda", 5)
    host_allocations(monkeypatch, dev, s.calls)
    k = make_entry(dev, "none-bf16-nvfp4")
    assert k._pending is init_order.pending_of(dev) and copy.deepcopy(k)._pending is k._pending
    assert make_entry(dev, "add-bf16")._pending is k._pending, "another entry of the device reads the same records"
    published, real = [], init_order.record
    monkeypatch.setattr(init_order, "record", lambda pending, tensors: (published.append(dict(k.buffers)), real(pending, tensors)))
    owned = k.outputs(3)
    half, blocks = HIDDEN // 2, HIDDEN // 16
    assert s.calls == [("empty", (3, HIDDEN)), ("empty", (3, half)), ("zeros", (128, blocks)), ("enter", dev), ("record", 100), ("leave", dev)]
    assert published == [{}], "the record is made before the set is in the entry's table"
    ((_, handle, spans),) = k._pending.values()
    assert handle == 100 and spans == spans_of(owned.values()) and bool((owned["scales"].view(U8) == 0).all())
    s.calls.clear()
    again = k.outputs(3)
    assert again is not owned and again is not k.buffers[3] and all(again[name] is owned[name] for name in ("out", "codes", "scales"))
    assert not s.calls and len(k._pending) == 1, "the set of a row count is allocated and recorded once"
    make_entry(dev, "add-bf16").outputs(3)
    assert len(k._pending) == 2, "a set the entry fills nothing of (no scales) is recorded too"
    s.calls.clear()
    row = make_entry(dev, "add-bf16-e4m3_row").outputs(3)  # the row form's set: nothing is filled (every launch writes every row scale)
    assert [c for c in s.calls if c[0] in ("empty", "zeros")] == [("empty", (3, HIDDEN)), ("empty", (3, HIDDEN)), ("empty", (3, 1))]
    assert [(name, t.dtype, tuple(t.shape)) for name, t in row.items()] == [("out", BF16, (3, HIDDEN)), ("codes", E4M3, (3, HIDDEN)), ("scales", F32, (3, 1))]
    assert len(k._pending) == 3 and list(k._pending.values())[-1][2] == spans_of(row.values()), "the row scales are part of the recorded set"


@pytest.mark.host_only_test
def test_a_call_orders_its_launch_behind_a_pending_record_over_any_operand_it_writes(monkeypatch):
    """The wiring, on stand-ins with the launch intercepted (no device): IN FRONT of the launch and on the LAUNCH stream, a call
    is ordered behind a pending record over the bytes of any operand it WRITES -- a passed output, the entry's own output of the
    row count, ``residual`` -- and behind none over an operand it only reads; without a record nothing but the launch happens."""
    s = stand_ins(monkeypatch)
    form = "add-bf16-nvfp4"
    k, _ = _intercepted_entry(monkeypatch, form)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: s.current)
    k.compiled[k.key()] = lambda *args: s.calls.append(("launch", int(args[-1])))
    ops, owned = _host_operands(form, 3), k.outputs(3)

    def ordering_of_a_call(over=None, **change):
        k._pending.clear()
        event = s.Event(False)
        if over is not None:
            k._pending[0] = (event, 7, spans_of((over,)))
        s.calls.clear()
        call = dict(ops, **change)
        k(*(call[name] for name in ("x", "residual", "weight", "scale", "out", "codes", "scales")))
        return [c for c in s.calls if c[0] in ("wait_event", "launch")], [("wait_event", 100, event), ("launch", 100)]

    for name in ("out", "codes", "scales", "residual"):
        got, ordered = ordering_of_a_call(ops[name])
        assert got == ordered, f"a record over the passed {name}"
    for name in ("out", "codes", "scales"):
        got, ordered = ordering_of_a_call(owned[name], **{name: None})
        assert got == ordered, f"a record over the entry-owned {name}"
    for name in ("x", "weight", "scale"):
        assert ordering_of_a_call(ops[name])[0] == [("launch", 100)], f"{name} is only read"
    assert ordering_of_a_call()[0] == [("launch", 100)] and s.calls == [("launch", 100)], "without a record: the launch alone"
    k.buffers.clear(), k._buffer_views.clear()
    got, ordered = ordering_of_a_call(ops["scales"])
    assert got == ordered, "a passed output while the entry holds no set of the call's row count"


@pytest.mark.host_only_test
def test_launch_writes_are_the_live_rows_of_every_operand_the_launch_writes():
    """The byte ranges a launch is ordered by (host arithmetic): every output of the form as RESOLVED for the call, and
    ``residual`` exactly when the form writes it (``add`` / ``store_residual``) -- each over the bytes a launch of ``rows`` rows
    writes (the live rows, not the tensor's extent; the whole padded scale bands of NVFP4; the row form's one fp32 per live row),
    never an operand the launch only reads."""
    rows = 3
    for form in ("add-bf16-nvfp4", "store-e4m3", "none-bf16-e4m3", "none-nvfp4", "add-bf16-e4m3_row", "none-e4m3_row"):
        add, store, bf16, quant = FORMS[form]
        k = make_entry("cpu", form)
        ops = _host_operands(form, rows, extra_rows=2)
        outs = {name: ops[name] for name in entry.produced_slots(k.cfg)}
        assert ("scales" in outs) == (quant in ("nvfp4", "e4m3_row")) and ("codes" in outs) == (quant is not None) and ("out" in outs) == bf16, form
        codes_width = HIDDEN // 2 if quant == "nvfp4" else HIDDEN
        scales_bytes = rows * kcfg.ROW_SCALE_BYTES if quant == "e4m3_row" else 128 * (HIDDEN // 16)
        size = dict(out=2 * rows * HIDDEN, codes=rows * codes_width, scales=scales_bytes, residual=2 * rows * HIDDEN)
        written = dict(outs, residual=ops["residual"]) if (add or store) else outs
        want = {(t.data_ptr(), t.data_ptr() + size[name]) for name, t in written.items()}
        assert set(k._launch_writes(rows, outs, ops["residual"])) == want and len(want) == len(written), form
        assert all(t.numel() * t.element_size() > size[name] for name, t in written.items()), "the operands are taller than the call"


@pytest.mark.host_only_test
def test_declines_an_unserved_compute_capability_by_name():
    ops = _host_operands("add-bf16-e4m3")
    for cc in ((9, 0), (8, 0), (12, 0), (12, 1), (11, 0)):
        with pytest.raises(NotImplementedError, match=rf"serves compute capability 10.x \(SM100-class\); this device is {cc[0]}.{cc[1]}"):
            _check("add-bf16-e4m3", ops, device_cc=cc)
        assert not entry.cc_supported(cc)
    assert all(entry.cc_supported(cc) for cc in ((10, 0), (10, 3), (10, 7))) and not entry.cc_supported(None)


@pytest.mark.host_only_test
def test_declines_cpu_operands_when_no_capability_is_given():
    ops = _host_operands("add-bf16-e4m3")
    with pytest.raises(NotImplementedError, match="serves CUDA tensors only; the operands are on cpu"):
        _check("add-bf16-e4m3", ops)


@pytest.mark.host_only_test
def test_compile_declines_an_unserved_part_on_the_entrys_own_path(monkeypatch):
    """The capability decline a CALLER reaches.  An entry never runs ``check_support``: its calls run the binding checks, and the part
    is gated in ``compile()`` -- at plan time, or behind the first call.  On MODELLED part facts (an entry for ``cuda:0`` with the
    device's compute capability patched: no device is touched) ``compile()``, ``compile(rows)`` and the first call on an unserved part
    are the typed decline by name, raised in front of the DSL gates, and nothing is compiled or allocated.  A served capability passes
    this gate and reaches the next one (the DSL, modelled as missing)."""
    from cudnn.frost import buffers

    form = "add-nvfp4"
    ops = _host_operands(form, own=False)
    for cc in ((12, 0), (9, 0), (8, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
        k = make_entry("cuda:0", form)
        text = rf"serves compute capability 10\.x \(SM100-class\); this device is {cc[0]}\.{cc[1]}"
        for rows in (None, 3):
            with pytest.raises(NotImplementedError, match=text):
                k.compile(rows)
        with monkeypatch.context() as bound:  # the first call compiles: with the binding checks stood in for, it reaches the same gate
            bound.setattr(entry, "check_binding", lambda *args, **kwargs: 3)
            with pytest.raises(NotImplementedError, match=text):
                k(ops["x"], ops["residual"], ops["weight"], ops["scale"])
        assert not k.compiled and not k.buffers and not k._buffer_views, "a declined compile builds and allocates nothing"
    monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))
    for cc in ((10, 0), (10, 3), (10, 7)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
        k = make_entry("cuda:0", form)
        with pytest.raises(NotImplementedError, match="requires nvidia-cutlass-dsl >= 4.8.0; the CuTe DSL is not installed"):
            k.compile()
        assert not k.compiled and not k.buffers


@pytest.mark.host_only_test
def test_compile_key_is_plan_time_only():
    """One key per entry whatever the row count; it changes with each field of the config."""
    k = make_entry("cpu", "add-bf16-e4m3", (True, None))
    assert k.key() == (k.cfg,) and all(k.cfg_for(rows) is k.cfg for rows in (1, 17, kcfg.MAX_ROWS))
    keys = {k.key()}
    for change in (
        dict(EPS=1e-5),
        dict(ADD=False),
        dict(ADD=False, STORE_RESIDUAL=True),
        dict(BF16_OUT=False),
        dict(QUANT="nvfp4"),
        dict(QUANT="e4m3_row"),
        dict(PDL_RELEASE=False),
        dict(PDL=False, PDL_RELEASE=False),
        dict(HIDDEN=2048),
    ):
        keys.add((replace(k.cfg, **change),))
    assert len(keys) == 10
    with pytest.raises(NotImplementedError, match="at most 8192 rows"):
        k.cfg_for(kcfg.MAX_ROWS + 1)


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the launch facts (cudnn.frost.launch_facts) -- the symbol of the compiled form, the form as plain data, the launch shape
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
@pytest.mark.parametrize("arm, arm_id", list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS)), ids=LAUNCH_ARM_IDS)
def test_launch_facts_equal_the_configuration_arithmetic_at_every_row_count(arm, arm_id):
    """EVERY served row count, 1 .. 8192, per form and launch arm: the launch shape is one thread block per row of ``hidden / 8``
    threads with the kernel's shared memory -- an fp32 slot per warp for each reduction over the block: 80 bytes, and 160 for the
    row form (the row sum and the row maximum) -- and the form is the config's fields -- nothing else, because the compile key is
    the config alone."""
    for form in FORMS:
        add, store, bf16, quant = FORMS[form]
        k = make_entry("cpu", form, arm)
        want_form = asdict(k.cfg)
        shared_memory = 160 if quant == "e4m3_row" else 80
        for rows in range(1, kcfg.MAX_ROWS + 1):
            shape = k.launch_shape_for(rows)
            assert shape == ((rows, 1, 1), (640, 1, 1), shared_memory), (form, rows, shape)
            assert all(type(v) is int for v in (*shape.grid, *shape.block, shape.shared_memory)), shape
            assert k.form_for(rows) == want_form, (form, rows)
        assert want_form == dict(
            HIDDEN=5120, EPS=1e-6, ADD=add, STORE_RESIDUAL=store, BF16_OUT=bf16, QUANT=quant, PDL=bool(arm[0]), PDL_RELEASE=arm_id == "wait-release"
        )


@pytest.mark.host_only_test
def test_launch_facts_are_plain_fresh_and_decline_an_unserved_row_count():
    """The facts are plain data, a fresh object per call (a caller's edit reaches nothing of the entry) and the entry's typed declines
    for a row count outside 1 .. 8192; a row count that is not an ``int`` is a ``ValueError`` that says so, as on every entry's
    launch facts."""
    k = make_entry("cpu", "add-nvfp4", (True, None))
    form = k.form_for(7)
    assert json.loads(json.dumps(form)) == form and type(form) is dict
    form["QUANT"] = "edited"
    assert k.form_for(7)["QUANT"] == "nvfp4" and k.cfg.QUANT == "nvfp4"
    for fact in (k.kernel_symbols_for, k.form_for, k.launch_shape_for):
        for rows in (0, -1):
            with pytest.raises(ValueError, match="rows must be at least 1"):
                fact(rows)
        with pytest.raises(NotImplementedError, match="at most 8192 rows.*got 8193"):
            fact(8193)
        for rows in (1.0, "1", None, True):
            with pytest.raises(ValueError, match="rows must be an int"):
                fact(rows)
        fact(8191)
        fact(8192)


class _CompiledStandIn:
    """What the entry keeps per compile key, as far as the launch facts read it: a compiled DSL host function carries ``kernel_info``,
    keyed by the symbols of the kernels it launches."""

    def __init__(self, *symbols):
        self.kernel_info = {symbol: {} for symbol in symbols}


@pytest.mark.host_only_test
def test_kernel_symbol_is_that_of_the_compiled_form_at_every_row_count():
    """Host-only, with a stand-in in the entry's compile cache: nothing compiled -> an empty tuple; once the form is compiled its ONE
    symbol answers every row count; a compiled kernel of another form is not named; a compiled object that does not expose its kernels
    is the typed decline, never a guess."""
    k = make_entry("cpu", "add-bf16-e4m3")
    assert k.kernel_symbols_for(1) == () == k.kernel_symbols_for(kcfg.MAX_ROWS)
    k.compiled[(replace(k.cfg, QUANT="nvfp4"),)] = _CompiledStandIn(SYMBOL + "other_0")
    assert k.kernel_symbols_for(1) == (), "a form the entry does not run is not named"
    k.compiled[k.key()] = _CompiledStandIn(SYMBOL + "A_0")
    assert all(k.kernel_symbols_for(rows) == (SYMBOL + "A_0",) for rows in (1, 2, 160, kcfg.MAX_ROWS))
    k.compiled[k.key()] = object()
    with pytest.raises(NotImplementedError, match=r"the add \+ RMSNorm \+ quantize decode step: the installed CuTe DSL .* does not expose the kernel symbols"):
        k.kernel_symbols_for(1)


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the DSL gates (installed -> version floor -> the part's target -> the compiler that assembles it)
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_declines_a_dsl_below_the_floor_by_version(monkeypatch):
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.7.1")))
    for msg in (entry._dsl_version_error(), entry._dsl_error((10, 3)), entry._dsl_error((10, 7))):
        assert "requires nvidia-cutlass-dsl >= 4.8.0" in msg and "found 4.7.1" in msg
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))
    assert entry._dsl_version_error() is None


@pytest.mark.host_only_test
def test_declines_a_missing_dsl(monkeypatch):
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))
    for msg in (entry._dsl_version_error(), entry._dsl_error((10, 3))):
        assert "requires nvidia-cutlass-dsl >= 4.8.0" in msg and "not installed" in msg


@pytest.mark.host_only_test
def test_declines_a_dsl_without_the_parts_target_by_name(monkeypatch):
    """A version floor does not guarantee the part's target: with the version gate passed and a DSL whose target list lacks ``sm_107a``
    (a controlled missing-target probe), cc 10.7 is declined naming the target and the DSL found, cc 10.3 is admitted.  The version
    gate runs first: a too-old DSL is reported as too old, and the target probe (the first gate that imports the DSL) is never reached."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: False)
    msg = entry._dsl_error((10, 7))
    assert msg is not None and "sm_107a" in msg and "nvidia-cutlass-dsl 4.8.0" in msg and msg.startswith(entry.NAME)
    assert entry._dsl_target_error((10, 3)) is None and entry._dsl_target_error((10, 0)) is None
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.7.0")))

    def unreachable():
        raise AssertionError("the target probe ran although the version gate declined")

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", unreachable)
    assert "found 4.7.0" in entry._dsl_error((10, 7))


@pytest.mark.host_only_test
def test_declines_a_compiler_that_rejects_the_parts_target(monkeypatch):
    """cc 10.7 under a DSL whose compiler is the CUDA 12 toolchain flavour: declined BEFORE JIT, naming the compiler found and the one
    required (the flavour rejects the ``sm_107a`` target at compile time although the DSL lists it).  cc 10.0 / 10.3 are served by
    both flavours."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(entry, "dsl_compiler_cuda_version", lambda: (12, 9))
    msg = entry._dsl_error((10, 7))
    assert msg is not None and "compute capability 10.7" in msg and "CUDA 13.4 or later" in msg and "compiles with CUDA 12.9" in msg and "cu13" in msg
    assert entry._dsl_error((10, 3)) is None and entry._dsl_error((10, 0)) is None
    for served in ((13, 4), (13, 6), (14, 0)):
        monkeypatch.setattr(entry, "dsl_compiler_cuda_version", lambda v=served: v)
        assert entry._dsl_error((10, 7)) is None
    monkeypatch.setattr(entry, "dsl_compiler_cuda_version", lambda: (13, 3))
    assert "compiles with CUDA 13.3" in entry._dsl_error((10, 7))


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: exports and the import boundary
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.host_only_test
def test_cudnn_level_export_resolves_to_the_entry():
    import importlib

    assert cudnn.AddNormQuantDecode is entry.AddNormQuantDecode
    frost = importlib.import_module("cudnn.norm.frost")
    assert frost.AddNormQuantDecode is entry.AddNormQuantDecode and frost.Cfg is kcfg.Cfg
    assert "AddNormQuantDecode" in cudnn._LAZY_OPTIONAL_IMPORTS and "AddNormQuantDecode" in cudnn._OPTIONAL_DEPENDENCY_INSTALL_HINTS
    assert entry.scale_rows is kcfg.scale_rows and entry.QUANT_FORMS is kcfg.QUANT_FORMS and entry.NAME == kcfg.NAME
    with pytest.raises(AttributeError):
        frost.NoSuchName


GOLDEN_CASES = ("add-bf16-e4m3-rows3", "store-e4m3-rows3", "none-e4m3-rows3", "add-nvfp4-rows3", "add-nvfp4-rows130", "add-bf16-nvfp4-ties-rows2")


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the rendering (the instructions that define the sum tree and the rounding chain), per claimed target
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
    from cudnn.norm.frost import add_norm_quant_decode as entry
    from cudnn.norm.frost.kernel import add_norm_quant_decode_f16 as mod

    print("COMPILER", int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
    half = lambda: cute.runtime.make_fake_tensor(dtype=cutlass.BFloat16, shape=(cute.sym_int(),), stride=(1,), assumed_align=16)
    byte = lambda: cute.runtime.make_fake_tensor(dtype=cutlass.Uint8, shape=(cute.sym_int(),), stride=(1,), assumed_align=16)
    one = lambda: cute.runtime.make_fake_tensor(dtype=cutlass.Float32, shape=(1,), stride=(1,), assumed_align=4)
    for spec in sys.argv[3:]:
        before = set(os.listdir(dump))
        parts = spec.split("|")
        add, store, bf16, quant, pdl, release = (None if p == "None" else (p == "True" if p in ("True", "False") else p) for p in parts[1:7])
        cfg = entry.make_cfg(5120, 1e-6, add=add, store_residual=store, bf16=bf16, quant=quant, pdl=pdl, pdl_release=release)
        if parts[0] == "bind":  # the launch arguments the ENTRY builds from CUDA tensors of that many rows
            import torch

            rows = int(parts[7])
            dev = torch.device("cuda", torch.cuda.current_device())
            k = entry.AddNormQuantDecode(dev, 5120, 1e-6, add=add, store_residual=store, bf16=bf16, quant=quant, pdl=pdl, pdl_release=release)
            slab = lambda: torch.zeros(rows, 5120, dtype=torch.bfloat16, device=dev)
            args = k._args(slab(), slab() if (add or store) else None, torch.zeros(5120, dtype=torch.bfloat16, device=dev),
                           torch.ones(1, dtype=torch.float32, device=dev) if cfg.TAKES_SCALE else None, k._owned_views(rows))
            cute.compile(mod.launch, cfg, *args, cutlass.Int32(rows), make_fake_stream())
        else:
            args = [half(), half() if (add or store) else None, half(), one() if cfg.TAKES_SCALE else None, half() if bf16 else None,
                    byte() if quant else None, byte() if quant in ("nvfp4", "e4m3_row") else None]
            cute.compile(mod.launch, cfg, *args, cutlass.Int32(2), make_fake_stream())
        for name in sorted(set(os.listdir(dump)) - before):
            print("KEPT", spec, name)
    print("COMPILED", arch)
    """)


def _spec(form, arm, kind="fake", rows=None):
    add, store, bf16, quant = FORMS[form]
    return "|".join(str(v) for v in (kind, add, store, bf16, quant, arm[0], arm[1]) + (() if rows is None else (rows,)))


def _render(tmp_path, arch, specs):
    """Run the probe for ``arch`` in a fresh process (the DSL reads its dump settings once, at the first import); returns the
    compiler's CUDA major and ``{spec: [kept file paths]}``.  A compile failure FAILS."""
    probe = tmp_path / "render_probe.py"  # a FILE, not ``python -c``: the DSL preprocessor re-reads a kernel's source through inspect
    probe.write_text(_RENDER_PROBE)
    dump = tmp_path / "dump"
    dump.mkdir()
    proc = subprocess.run([sys.executable, str(probe), str(dump), arch, *specs], capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, f"trace-compile for {arch} failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-3000:]}"
    lines = proc.stdout.splitlines()
    assert f"COMPILED {arch}" in lines, proc.stdout[-2000:]
    major = int(next(ln for ln in lines if ln.startswith("COMPILER")).split()[1])
    kept = {}
    for ln in lines:
        if ln.startswith("KEPT "):
            _, spec, name = ln.split(" ", 2)
            kept.setdefault(spec, []).append(str(dump / name))
    return major, kept


def _nvdisasm_candidates():
    import shutil

    cands = []
    if os.environ.get("CUDA_PATH"):
        cands.append(os.path.join(os.environ["CUDA_PATH"], "bin", "nvdisasm"))
    on_path = shutil.which("nvdisasm")
    if on_path:
        cands.append(on_path)
    return [c for c in dict.fromkeys(cands) if os.path.isfile(c) and os.access(c, os.X_OK)]


def _sass(cubin):
    """The disassembly of a cubin by the first nvdisasm that decodes it, or None (a toolkit older than the target decodes nothing)."""
    for nvd in _nvdisasm_candidates():
        try:
            proc = subprocess.run([nvd, "-c", cubin], capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.splitlines()
    return None


def _body(text):
    """A rendering from its entry on, with the symbol normalized."""
    return re.sub(SYMBOL + r"\w+", "ENTRY", text[text.index(".entry") :])


def _without_pdl_blocks(text):
    """A rendering without its ``griddepcontrol`` inline blocks (the three lines of each)."""
    lines, keep, i = text.splitlines(), [], 0
    while i < len(lines):
        if "// begin inline asm" in lines[i] and i + 2 < len(lines) and "griddepcontrol" in lines[i + 1]:
            i += 3
            continue
        keep.append(lines[i])
        i += 1
    return "\n".join(keep)


def _global_loads(lines):
    """``[(line index, parameter position)]`` of a rendering's global loads in text order.  Each load's address register is traced back
    to the kernel parameter it was formed from -- the parameter's own register, or one ``add.s64`` of an offset to it -- in one forward
    pass over the text; ``None`` for an address that does not trace (the caller fails on it)."""
    base, loads = {}, []
    for i, ln in enumerate(lines):
        param = re.match(r"\s*ld\.param\.b64\s+(%rd\d+), \[\w+_param_(\d+)\];", ln)
        if param:
            base[param.group(1)] = int(param.group(2))
            continue
        add = re.match(r"\s*add\.s64\s+(%rd\d+), (%rd\d+), (%rd\d+);", ln)
        if add:
            origin = base.get(add.group(2), base.get(add.group(3)))
            base.pop(add.group(1), None)
            if origin is not None:
                base[add.group(1)] = origin
            continue
        load = re.match(r"\s*ld\.global\.\S+\s.*\[(%rd\d+)(?:\+\d+)?\];", ln)
        if load:
            loads.append((i, base.get(load.group(1))))
    return loads


def _slot_sites(lines):
    """A rendering's slot accesses and thread-block barriers in text order: ``[(kind, address operand)]``, ``kind`` one of ``"st"``
    (a 32-bit shared store), ``"bar"`` (the thread-block barrier; no operand) and ``"ld"`` (a 32-bit shared load)."""
    sites = []
    for ln in lines:
        store = re.match(r"\s*st\.shared\.b32\s+\[([^\]]+)\],", ln)
        load = re.match(r"\s*ld\.shared\.b32\s+%r\d+, \[([^\]]+)\];", ln)
        if store or load:
            sites.append(("st" if store else "ld", (store or load).group(1)))
        elif re.match(r"\s*bar\.sync\s+0;", ln):
            sites.append(("bar", None))
    return sites


def _assert_slot_arrays(lines, reductions, slot_bytes, what):
    """ONE SLOT ARRAY PER REDUCTION over the block, read from the PTX text.  The counts of the rendering cell do not show it: two
    reductions on one array keep every count and are a refill behind a barrier -- a warp's maximum stored over a sum that a lane
    of another warp has not loaded yet, a row total that depends on timing.  Every branch of the rendering is forward (asserted),
    so its text order is the order on every path.  Per reduction, in that order: lane 0's slot store, the thread-block barrier, the
    slot load -- each load behind the barrier that follows its store and in front of the next reduction's store.  The store and
    the load of reduction ``k`` address the first reduction's two address registers ``+ k x slot_bytes`` (each register written
    once): the arrays are disjoint, each starting where the one in front of it ends."""
    labels = {m.group(1): i for i, m in enumerate(re.match(r"\s*(\$\w+):", ln) for ln in lines) if m}
    for i, ln in enumerate(lines):
        target = re.search(r"\bbra(?:\.uni)?\s+(\$\w+);", ln)
        assert target is None or labels.get(target.group(1), -1) > i, f"{what}: a backward branch ({ln.strip()}): the text order is not the order on every path"
    sites = _slot_sites(lines)
    assert [kind for kind, _ in sites] == ["st", "bar", "ld"] * reductions, f"{what}: the slot stores, barriers and slot loads come as {[k for k, _ in sites]}"
    for kind in ("st", "ld"):
        operands = [operand for k, operand in sites if k == kind]
        base = operands[0]
        assert re.fullmatch(r"%r\d+", base), f"{what}: the first slot {kind} addresses {base!r}, not one register"
        want = [base] + [f"{base}+{k * slot_bytes}" for k in range(1, reductions)]
        assert operands == want, f"{what}: the slot {kind} addresses are {operands}; one array per reduction is {want}"
        written = sum(len(re.findall(rf"(?:^|[;{{])\s*\S+\s+{re.escape(base)},", ln)) for ln in lines)  # as a destination, inline blocks included
        assert written == 1, f"{what}: the address register {base} of the slot {kind} is written {written} times"


def _assert_wait_position(lines, form, release, what):
    """The dependent-launch sites of a rendering that waits, read from the PTX text.  The wait sits in the kernel's entry block (no
    label and no branch in front of it, so the text order in front of it is the execution order).  In front of it: the 128-bit load of
    ``weight`` and, in a form that takes a scale (static E4M3, NVFP4), the 32-bit load of ``scale`` -- nothing else is read from
    global memory and nothing is stored; the row form reads the weight alone.  Behind it: the loads of ``x`` and, under the add, of
    the residual, and every global store.  With the release: ``griddepcontrol.launch_dependents`` is the very next instruction."""
    add, store, bf16, quant = FORMS[form]
    takes_scale = quant in ("e4m3_static", "nvfp4")
    operands = ["x"] + ["residual"] * int(add or store) + ["weight"] + ["scale"] * int(takes_scale)  # the leading kernel parameters, in order
    at = next(i for i, ln in enumerate(lines) if "griddepcontrol.wait" in ln)
    head = lines[lines.index("{") + 1 : at]
    assert not any(re.match(r"\s*(\$\w+:|bra\b|call\b|ret\b)", ln) for ln in head), f"{what}: the wait is not in the kernel's entry block"
    loads = _global_loads(lines)
    assert all(p is not None and p < len(operands) for _, p in loads), f"{what}: a global load whose address does not trace to an input operand: {loads}"
    before = sorted(operands[p] for i, p in loads if i < at)
    behind = sorted(operands[p] for i, p in loads if i > at)
    assert before == sorted(["weight"] + ["scale"] * int(takes_scale)), f"{what}: the global loads in front of the wait are {before}"
    assert behind == sorted(["x"] + ["residual"] * int(add)), f"{what}: the global loads behind the wait are {behind}"
    assert not any("st.global" in ln for ln in head), f"{what}: a global store in front of the wait"
    following = next(ln.strip() for ln in lines[at + 1 :] if "inline asm" not in ln)
    assert (following == "griddepcontrol.launch_dependents;") == release, f"{what}: the instruction behind the wait is {following!r}"


@pytest.mark.host_only_test
@pytest.mark.host_only(100)
@pytest.mark.parametrize("arch, cc", (("sm_100a", (10, 0)), ("sm_103a", (10, 3)), ("sm_107a", (10, 7))))
def test_rendering_pins_the_convention(arch, cc, tmp_path):
    """Trace-compile the kernel for a claimed target on this box (fake tensors with symbolic extents: no device needed) in all
    twenty-one forms x three launch arms and pin the instructions that ARE the contract.  In EVERY rendering: eight ``fma.rn.f32``
    (the fused sum of squares, never a separate multiply and add), one ``bar.sync``, one ``st.shared`` and one ``ld.shared`` per
    reduction over the block (the warp sums; in the row form the warp maxima too: two of each), one
    ``rsqrt.approx.f32`` and one ``div.rn.f32`` by the width (the immediate ``0f45A00000`` = 5120; never ``div.approx`` / ``div.full`` /
    ``rsqrt.approx.ftz``), eps as ``0f358637BD``, eight ``cvt.rn.bf16.f32`` (the rounding of record), no ``mbarrier`` / ``cp.async`` /
    ``tcgen05``, ``.reqntid 640``, and the symbol = the kernel's name + the form text inside the first 100 characters.  Per form: ten
    ``shfl.sync.bfly`` (eleven with NVFP4: the block maximum); a 128-bit global load of ``x`` and of ``weight`` (one more with the add); a
    128-bit bf16 store per written bf16 operand; static E4M3: the reciprocal ``div.rn.f32`` with the immediate numerator 1.0, eight
    ``cvt.rn.satfinite.e4m3x2.f32`` and eight one-byte stores; NVFP4: ONE E4M3 convert (the block scale), two ``rcp.approx.ftz.f32``,
    fp32(1/6) as the bits ``0x3E2AAAAB``, four ``cvt.rn.satfinite.e2m1x2.f32``, one 32-bit store of the codes and one one-byte store of
    the scale; the row form: two ``redux.sync.max.f32`` (one per warp level of the row maximum; no shuffle more), three
    ``div.rn.f32`` (the width, the maximum by 448, the reciprocal with the immediate numerator 1.0), the floor as the bits
    ``0x36924925``, eight ``min.xorsign.abs.f32``, four ``cvt.rn.satfinite.e4m3x2.f32``, ONE 64-bit store of the eight codes and
    ONE 32-bit fp32 store of the row scale, no one-byte store; ``griddepcontrol.wait`` exactly under ``pdl`` and
    ``launch_dependents`` exactly under ``pdl_release``; the kernel's
    parameters = ``x`` and ``weight`` plus the form's live optional operands (a dead operand is dropped, never bound).  THE POSITION
    OF THE WAIT (the contract of ``pdl``; ``_assert_wait_position``), in every rendering that waits: it sits in the kernel's entry
    block; the loads of ``weight`` and of ``scale`` are the only global accesses in front of it; the loads of ``x`` and of the
    residual and every global store follow it; the release, where the arm has one, is the very next instruction.  Within a form the
    three arms differ ONLY in the ``griddepcontrol`` blocks (the launch knobs move no arithmetic).  ONE SLOT ARRAY PER REDUCTION
    (``_assert_slot_arrays``), which no count shows: every branch is forward; per reduction the slot store, the barrier and the slot
    load come in that order; the second reduction's store and load address the first one's registers + 4 x WARPS bytes.  With an
    nvdisasm that decodes the cubin, also the SASS: one ``BAR.SYNC``, one shared store and one shared load per reduction, in the
    order store, barrier, load, no spill, ``ACQBULK`` / ``PREEXIT`` as the arm says, and the
    same order in the compiled kernel (the weight's and the scale's ``LDG`` in front of ``ACQBULK``, every other ``LDG`` and every
    ``STG`` behind it, no global access between ``ACQBULK`` and ``PREEXIT``).  A compile failure FAILS; a DSL that does not serve
    the target (version, target list, compiler) SKIPS with the gate's text."""
    msg = entry._dsl_error(cc)
    if msg is not None:
        pytest.skip(msg)
    cells = [(form, arm, arm_id) for form in FORMS for arm, arm_id in zip(LAUNCH_ARMS, LAUNCH_ARM_IDS)]
    major, kept = _render(tmp_path, arch, [_spec(form, arm) for form, arm, _ in cells])
    bodies = {}
    for form, arm, arm_id in cells:
        files = kept.get(_spec(form, arm), [])
        ptx_files = [f for f in files if f.endswith(".ptx")]
        assert len(ptx_files) == 1, f"{arch} {form} {arm_id}: expected one PTX, kept {files}"
        ptx = Path(ptx_files[0]).read_text()
        lines = ptx.splitlines()
        count = lambda needle: sum(1 for ln in lines if needle in ln)  # noqa: E731
        add, store, bf16, quant = FORMS[form]
        e4, fp4, row = quant == "e4m3_static", quant == "nvfp4", quant == "e4m3_row"
        reductions = 2 if row else 1  # over the block: the row sum; the row form's row maximum
        stores128 = int(bf16) + int(add or store)
        wait, release = arm_id != "plain", arm_id == "wait-release"
        want = {
            "fma.rn.f32": 8,
            "bar.sync": reductions,
            "st.shared": reductions,
            "ld.shared": reductions,
            "rsqrt.approx.f32": 1,
            "0f45A00000": 1,
            "0f358637BD": 1,
            "cvt.rn.bf16.f32": 8,
            "mbarrier": 0,
            "cp.async": 0,
            "tcgen05": 0,
            "div.approx": 0,
            "div.full": 0,
            "rsqrt.approx.ftz": 0,
            "shfl.sync.bfly": 11 if fp4 else 10,
            "div.rn.f32": 3 if row else (2 if e4 else 1),
            "ld.global.v4": 2 + int(add),
            "st.global.v4": stores128,
            "cvt.rn.bf16x2.f32": 4 * stores128,
            "cvt.rn.satfinite.e4m3x2.f32": 8 if e4 else (4 if row else (1 if fp4 else 0)),
            "cvt.rn.satfinite.e2m1x2.f32": 4 if fp4 else 0,
            "rcp.approx.ftz.f32": 2 if fp4 else 0,
            "st.global.b8": 8 if e4 else (1 if fp4 else 0),
            "redux.sync.max.f32": 2 * int(row),
            "min.xorsign.abs.f32": 8 * int(row),
            "st.global.v2": int(row),
            "st.global.f32": int(row),
            "griddepcontrol.wait": int(wait),
            "griddepcontrol.launch_dependents": int(release),
        }
        what = f"{arch} {form} {arm_id} (compiler CUDA {major})"
        got = {needle: count(needle) for needle in want}
        assert got == want, f"{what}: " + ", ".join(f"{k} {got[k]} (want {want[k]})" for k in want if got[k] != want[k])
        assert f".target {arch}" in ptx and ".reqntid 640, 1, 1" in ptx, what
        assert sum(1 for ln in lines if "div.rn.f32" in ln and "0f3F800000," in ln) == int(e4 or row), f"{what}: the reciprocal's immediate numerator"
        assert sum(1 for ln in lines if "1042983595" in ln or "3E2AAAAB" in ln) == int(fp4), f"{what}: fp32(1/6) as bits"
        assert sum(1 for ln in lines if "915556645" in ln or "36924925" in ln) == int(row), f"{what}: the row scale's floor as bits"
        params = len(re.findall(r"^\s*\.param", ptx, re.M))
        # x and weight; the residual; scale (static, NVFP4); out; codes; the third output slot (NVFP4 block scales, row scales)
        live = 2 + int(add or store) + int(e4 or fp4) + int(bf16) + int(quant is not None) + int(fp4 or row)
        assert params == live, f"{what}: {params} kernel parameters, the form has {live} live operands"
        symbol = re.search(r"\.entry\s+(\w+)", ptx).group(1)
        head = SYMBOL + str(_cfg(form, arm))
        assert symbol.startswith(head + "_") and len(head) <= 100, f"{what}: the symbol {symbol[:120]} does not carry the form in its first 100 characters"
        _assert_slot_arrays(lines, reductions, 4 * _cfg(form, arm).WARPS, what)
        if wait:
            _assert_wait_position(lines, form, release, what)
        bodies[(form, arm_id)] = _body(ptx)
        cubins = [f for f in files if f.endswith(".cubin")]
        sass = _sass(cubins[0]) if cubins else None
        if sass is not None:
            n = lambda needle: sum(1 for ln in sass if needle in ln)  # noqa: E731
            assert n("BAR.SYNC") == n("STS") == n("LDS") == reductions, f"{what}: a barrier, a slot store and a slot load per reduction in the SASS"
            order = [key for ln in sass for key in ("STS", "BAR.SYNC", "LDS") if key in ln]
            assert order == ["STS", "BAR.SYNC", "LDS"] * reductions, f"{what}: the slot stores, barriers and slot loads come as {order} in the SASS"
            assert n(" STL") == 0 and n(" LDL") == 0, f"{what}: a spill in the SASS"
            assert n("ACQBULK") == int(wait) and n("PREEXIT") == int(release), what
            assert n("STG.E.128") == stores128 and n("STG.E.U8") == (8 if e4 else (1 if fp4 else 0)), f"{what}: the store forms in the SASS"
            assert n("STG.E.64") == int(row), f"{what}: the row form's eight codes are one 64-bit store in the SASS"
            assert n("FCHK") == (3 if row else (2 if e4 else 1)) and n("MUFU.RSQ") >= 1, f"{what}: the IEEE divisions and the reciprocal root in the SASS"
            if wait:  # the compiled order: the constants' loads, the wait, the release, then every other global access
                acq = next(i for i, ln in enumerate(sass) if "ACQBULK" in ln)
                head = sass[:acq]
                assert not any(re.match(r"\s*\.L_x_\d+:", ln) or " BRA " in ln for ln in head), f"{what}: the wait is not in the entry block of the SASS"
                assert sum("LDG" in ln for ln in head) == 1 + int(e4 or fp4), f"{what}: the global loads in front of the wait in the SASS"
                assert not any("STG" in ln for ln in head), f"{what}: a global store in front of the wait in the SASS"
                assert sum("LDG" in ln for ln in sass[acq:]) == 1 + int(add), f"{what}: the global loads behind the wait in the SASS"
                if release:
                    pre = next(i for i, ln in enumerate(sass) if "PREEXIT" in ln)
                    assert acq < pre and not any("LDG" in ln or "STG" in ln for ln in sass[acq:pre]), f"{what}: the release is not directly behind the wait"
    for form in FORMS:
        plain = _without_pdl_blocks(bodies[(form, "plain")])
        for arm_id in ("wait", "wait-release"):
            assert _without_pdl_blocks(bodies[(form, arm_id)]) == plain, f"{arch} {form}: the {arm_id} arm changes more than its griddepcontrol blocks"


def test_entry_binding_compiles_the_pinned_rendering(tmp_path):
    """Rule 4 on the compiled kernel: the launch arguments the ENTRY builds from CUDA tensors -- of 1 row and of 8192 rows -- compile
    to the PTX text of the fake-tensor rendering pinned above, byte for byte, the kernel symbol and its parameter block included.  So
    the kernel the entry ships is the pinned one whatever row count it is compiled at: no extent of an operand enters it.  Compile-only,
    for ``sm_100a`` (a target both compiler flavours assemble): any CUDA device serves, whatever its compute capability; nothing is
    launched.  The row form's fp32 row scales are bound as bytes, four per row: one row is a view of four elements, so the view
    is layout-dynamic at every row count like every other slab."""
    if not torch.cuda.is_available():
        pytest.skip("a CUDA device is required to build the entry's launch arguments (any compute capability: the cell compiles, never launches)")
    msg = entry._dsl_error((10, 0))
    if msg is not None:
        pytest.skip(msg)
    arm = (True, None)
    for form in ("add-bf16-e4m3", "none-bf16-nvfp4", "add-e4m3_row"):
        texts = []
        # one fresh process per rendering: inside one process the DSL serves the second binding from its own compile cache and keeps no file
        for tag, spec in (
            ("fake", _spec(form, arm)),
            ("rows1", _spec(form, arm, "bind", 1)),
            (f"rows{kcfg.MAX_ROWS}", _spec(form, arm, "bind", kcfg.MAX_ROWS)),
        ):
            sub = tmp_path / f"{form}-{tag}"
            sub.mkdir()
            _, kept = _render(sub, "sm_100a", [spec])
            ptx_files = [f for f in kept.get(spec, []) if f.endswith(".ptx")]
            assert len(ptx_files) == 1, f"{spec}: expected one PTX, kept {kept.get(spec)}"
            texts.append(Path(ptx_files[0]).read_text())
        entry_line = lambda text: next(ln for ln in text.splitlines() if ".entry" in ln)  # noqa: E731
        for text, rows in zip(texts[1:], (1, kcfg.MAX_ROWS)):
            assert (
                text == texts[0]
            ), f"{form}: the entry's launch arguments ({rows} rows) compile to another kernel than the pinned rendering:\n  pinned: {entry_line(texts[0])}\n  entry:  {entry_line(text)}"


# ---------------------------------------------------------------------------------------------------------------------------
# device
# ---------------------------------------------------------------------------------------------------------------------------
_ENTRIES = {}


def _entry(dev, form, arm=(None, None)):
    """One entry per (device, form, launch arm) for the cells that only launch (an entry is one compiled kernel for every row count)."""
    key = (str(dev), form, arm)
    if key not in _ENTRIES:
        _ENTRIES[key] = make_entry(dev, form, arm)
    return _ENTRIES[key]


def _bits(t):
    """A tensor as its bit pattern: bf16 through int16 (a signed zero and a NaN payload are their own values), codes through uint8."""
    return t.view(I16) if t.dtype == BF16 else t.view(U8)


def _launch(k, x, residual, weight, scale, **outs):
    """One call of ``k`` with the operands its form takes (``None`` for the others)."""
    cfg = k.cfg
    return k(x, residual if (cfg.ADD or cfg.STORE_RESIDUAL) else None, weight, scale if cfg.TAKES_SCALE else None, **outs)


def _snap(k, x, res0, weight, scale, **outs):
    """One call on a FRESH copy of the residual (it is in / out); ``{name: cloned tensor}`` of the residual after the call and of
    every output the form produces."""
    cfg = k.cfg
    residual = res0.clone() if (cfg.ADD or cfg.STORE_RESIDUAL) else None
    out, codes, scales = _launch(k, x, residual, weight, scale, **outs)
    torch.cuda.synchronize()
    got = dict(residual=residual, out=out, codes=codes, scales=scales)
    return {name: t.clone() for name, t in got.items() if t is not None}


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(_bits(a), _bits(b)))


def _assert_same(got, want, label, names=None):
    for name in want if names is None else names:
        assert _same(got[name], want[name]), f"{label}: {name} differs in {int((_bits(got[name]) != _bits(want[name])).sum())} of {got[name].numel()} elements"


_OPERANDS, _BRACKETS = {}, {}


def _reference_operands(dev, kind):
    """The operand set of a kind for the row ceiling (one draw per kind: the cells slice its first rows)."""
    key = (str(dev), kind)
    if key not in _OPERANDS:
        _OPERANDS[key] = make_operands(max(ROWS), HIDDEN, dev, seed=17 if kind == "random" else 23, kind=kind)
    return _OPERANDS[key]


def _reference_bracket(dev, kind, add, rows):
    """The fp64 bracket of the first ``rows`` rows of a kind's operands (it depends on the operands and the residual mode's function
    only: every form and every scale of one function shares it)."""
    from add_norm_quant_utils import y_bracket

    key = (str(dev), kind, add, rows)
    if key not in _BRACKETS:
        xs, rs, w = _reference_operands(dev, kind)
        _BRACKETS[key] = y_bracket(xs[:rows], rs[:rows], w, add)
    return _BRACKETS[key]


@pytest.mark.parametrize("kind", ("random", "structured"))
@pytest.mark.parametrize("form", sorted(FORMS))
def test_matches_the_reference(form, kind):
    """Every form at fourteen row counts (1 .. 1024: one thread block, a partial and a full scale tile, more rows than one scheduling
    wave holds) on random and structured operands and several scales: the residual bitwise, the normalized value inside the fp64
    bracket (and, on random operands, off the true nearest no more often than the arithmetic allows), the E4M3 codes and the NVFP4
    block scales bitwise the model on the kernel's own bf16 value, the NVFP4 codes inside the reciprocal bracket, the row form's row
    scales and codes bitwise the per-row rule on the kernel's own bf16 value.  A form that does not write the bf16 value is checked
    against its twin form's (and writes the twin's code bytes).  The scale moves the codes only: the normalized value and the
    residual of every scale are the bytes of the first (the row form takes no scale: one call per row count)."""
    dev = _device_or_skip()
    add, store, bf16, quant = FORMS[form]
    k = _entry(dev, form)
    twin = None if bf16 else _entry(dev, twin_form(form))
    xs, rs, w = _reference_operands(dev, kind)
    scales = {None: (None,), "e4m3_static": E4M3_SCALES, "nvfp4": NVFP4_SCALES, "e4m3_row": (None,)}[quant]
    for rows in ROWS:
        x, res0 = xs[:rows], rs[:rows]
        bracket = _reference_bracket(dev, kind, add, rows)
        first = None
        for value in scales if rows in (1, 17, 160) else scales[:2]:
            scale = None if value is None else scale_tensor(value, dev)
            label = f"{form} rows {rows} {kind} scale {value}"
            got = _snap(k, x, res0, w, scale)
            y = None
            if twin is not None:
                ref = _snap(twin, x, res0, w, scale)
                if first is None:
                    assert_y(ref["out"], x, res0, w, add, share_bound=kind == "random", label=label + " (twin)", bracket=bracket)
                _assert_same(got, ref, label + ": against the form that also writes bf16", names=list(got))
                y = ref["out"]
            if first is None:
                assert_reference(form, got, x, res0, w, scale, y=y, share_bound=kind == "random", label=label, bracket=bracket)
                first = dict(got, y=y)
            else:
                _assert_same(got, first, label + ": the scale moves codes only", names=[n for n in ("out", "residual") if n in got])
                if twin is not None:
                    assert _same(y, first["y"]), label + ": the twin's bf16 value does not depend on the scale"
                assert_reference(form, dict(got, **({"out": first["out"]} if bf16 else {})), x, res0, w, scale, y=y, label=label, bracket=bracket)
    assert len(k.compiled) == 1, "one compiled kernel served every row count"


@pytest.fixture(scope="module")
def ceiling_operands():
    """One operand set of ``MAX_ROWS`` rows of ONE operand kind at a time and, per residual function, the fp64 bracket of each of its
    slabs of ``WAVE_ROWS`` rows: built by the first cell of a kind that asks, dropped when a cell of the other kind asks (the cells
    run kind by kind) and when the module's cells are through."""
    cache = {}
    yield cache
    cache.clear()


def _slab(got, quant, begin, end):
    """Rows ``begin .. end - 1`` of one launch's bytes as the bytes of a call of those rows (``begin`` a multiple of the 128 rows of a
    scale tile): every output is row-major, and a slab's NVFP4 block scales are the whole scale tiles that hold its rows."""
    assert begin % kcfg.SF_TILE_ROWS == 0
    return {name: t[begin : begin + kcfg.scale_rows(end - begin)] if (name == "scales" and quant == "nvfp4") else t[begin:end] for name, t in got.items()}


def _logical(got, quant, rows):
    """One launch's bytes with the NVFP4 block scales of its ``rows`` live rows in (row, block) order: what two calls of different row
    counts compare row by row."""
    return {name: scale_bytes_of_rows(t, rows) if (name == "scales" and quant == "nvfp4") else t for name, t in got.items()}


@pytest.mark.parametrize("form", sorted(FORMS))
@pytest.mark.parametrize("kind", ("random", "structured"))
def test_matches_the_reference_at_the_row_ceiling(form, kind, ceiling_operands):
    """ONE call of every form at the row ceiling and ONE call one row below it (8192 rows: 64 whole scale tiles and the last served
    element index; 8191 rows: the last scale tile a partial one; either is many scheduling waves), on random and on structured
    operands (the kinds of ``test_matches_the_reference``: every structured row carries large entries, zero blocks, sign runs and
    negative zeros, so every slab of the call holds them).  The 8192-row call is held to the references of
    ``test_matches_the_reference``, slab by slab of 1024 rows (the references are row-wise, and a slab is the operand count they run
    at there; as there, the count off the true nearest is bounded on random operands only).  It is then compared with the entry
    called on the same operands 1024 rows at a time: every byte of the residual and of every output is equal, so the row count moved
    nothing.  The 8191-row call writes, on its rows, the bytes of the 8192-row call, and its last slab -- 1023 rows, with the pad row
    of its scale tile -- is held to the references by itself.  A form that does not write the bf16 value is checked against its twin
    form's, as at the smaller row counts."""
    dev = _device_or_skip()
    add, store, bf16, quant = FORMS[form]
    rows, below = kcfg.MAX_ROWS, kcfg.MAX_ROWS - 1
    assert rows % WAVE_ROWS == 0 and below % kcfg.SF_TILE_ROWS == kcfg.SF_TILE_ROWS - 1, "whole slabs; one row below the ceiling leaves a pad row"
    if ceiling_operands.get("kind") != kind:
        ceiling_operands.clear()
        ceiling_operands.update(kind=kind, operands=make_operands(rows, HIDDEN, dev, seed=29, kind=kind))
    x, res0, w = ceiling_operands["operands"]
    if ("bracket", add) not in ceiling_operands:
        ceiling_operands[("bracket", add)] = [y_bracket(x[b : b + WAVE_ROWS], res0[b : b + WAVE_ROWS], w, add) for b in range(0, rows, WAVE_ROWS)]
    brackets = ceiling_operands[("bracket", add)]
    k = _entry(dev, form)
    twin = None if bf16 else _entry(dev, twin_form(form))
    scale = default_scale(quant, dev)
    assert k.launch_shape_for(rows).grid == (rows, 1, 1) and k.launch_shape_for(below).grid == (below, 1, 1)
    whole = _snap(k, x, res0, w, scale)
    y = None
    if twin is not None:
        ref = _snap(twin, x, res0, w, scale)
        _assert_same(whole, ref, f"{form} {kind} rows {rows}: against the form that also writes bf16", names=list(whole))
        y = ref["out"]
    for index, begin in enumerate(range(0, rows, WAVE_ROWS)):
        end = begin + WAVE_ROWS
        label = f"{form} {kind} rows {begin} .. {end - 1} of ONE call of {rows} rows"
        if twin is not None:
            assert_y(y[begin:end], x[begin:end], res0[begin:end], w, add, share_bound=kind == "random", label=label + " (twin)", bracket=brackets[index])
        assert_reference(
            form,
            _slab(whole, quant, begin, end),
            x[begin:end],
            res0[begin:end],
            w,
            scale,
            y=None if y is None else y[begin:end],
            share_bound=kind == "random",
            label=label,
            bracket=brackets[index],
        )
    # the same operands, 1024 rows per call: the bytes of the one call
    pieces = [_logical(_snap(k, x[b : b + WAVE_ROWS], res0[b : b + WAVE_ROWS], w, scale), quant, WAVE_ROWS) for b in range(0, rows, WAVE_ROWS)]
    chunked = {name: torch.cat([piece[name] for piece in pieces]) for name in whole}
    _assert_same(_logical(whole, quant, rows), chunked, f"{form} {kind}: ONE call of {rows} rows against {len(pieces)} calls of {WAVE_ROWS} rows")
    # one row below the ceiling: the bytes of the 8192-row call on its rows, and its last slab against the references by itself
    lower = _snap(k, x[:below], res0[:below], w, scale)
    want = {name: t[:below] for name, t in _logical(whole, quant, rows).items()}
    _assert_same(_logical(lower, quant, below), want, f"{form} {kind}: ONE call of {below} rows against its rows inside the call of {rows} rows")
    begin = rows - WAVE_ROWS
    assert_reference(
        form,
        _slab(lower, quant, begin, below),
        x[begin:below],
        res0[begin:below],
        w,
        scale,
        y=None if y is None else y[begin:below],
        label=f"{form} {kind} rows {begin} .. {below - 1} of ONE call of {below} rows",
        bracket=tuple(t[: below - begin] for t in brackets[-1]),
    )
    assert len(k.compiled) == 1, "the compiled kernel of every other row count served the ceiling"


def _assert_exact_nvfp4_codes(codes, y, block_scale, gs, rows):
    """The exact cells' codes against exact arithmetic: ``a = y x (gs / F)`` in fp64 (``F`` the stored block scale; a zero ``F`` encodes
    the signed zero of ``y``).  Blocks 0-3 and 21 (power-of-two ``F``) and the all-zero block 20: the code is EXACTLY the nearest,
    ties to the even code.  Blocks 8-9 (``F`` = 1.5, 1.75 times the global scale): fourteen elements each sit exactly on an E2M1
    midpoint and take one of the midpoint's two neighbours; the other two (the maximum, the zero) are exact."""
    a = torch.where(block_scale != 0, y * gs / block_scale.clamp(min=1e-30), y * 0.0)
    exact = e2m1_codes(a)
    for lo, hi, what in ((0, 64, "power-of-two block scales"), (320, 336, "the all-zero block"), (336, 352, "a block at its maximum")):
        assert torch.equal(codes[:, lo:hi], exact[:, lo:hi]), f"global scale {gs}: {what}: the codes are exact"
    assert torch.equal(codes[:, 320:336], torch.signbit(y[:, 320:336]).to(U8) << 3), "an all-zero block: the signed zero's code (0 or 8)"
    mids = torch.tensor(E2M1_MIDPOINTS, dtype=torch.float64)
    mag, sign = a[:, 128:160].abs(), torch.signbit(a[:, 128:160]).to(U8) << 3
    tie = torch.isin(mag, mids)
    assert int(tie.sum()) == rows * 2 * 14, "blocks 8 and 9: fourteen exact ties each"
    got = codes[:, 128:160]
    lower, upper = torch.bucketize(mag, mids, right=False).to(U8) | sign, torch.bucketize(mag, mids, right=True).to(U8) | sign
    assert bool(((got == lower) | (got == upper))[tie].all()), f"global scale {gs}: a tie element's code is one of the tie's two neighbours"
    assert torch.equal(got[~tie], exact[:, 128:160][~tie]), f"global scale {gs}: the elements beside the ties are exact"


@pytest.mark.parametrize("form", ("add-bf16-nvfp4", "store-bf16-nvfp4", "none-nvfp4"))
def test_exact_cells_nvfp4(form):
    """The exact construction (``x = +-1``, the weight places ``y``): the bf16 output is bitwise the targets; the block scales are
    bitwise ``e4m3(gs x (max x fp32(1/6)))`` -- 1.0, 2.0, 0.125, 16.0, 1.5, 1.75, zero for the all-zero block -- under global scales 1
    and 0.25.  Power-of-two block scales: the codes are EXACT (the encode scale and its reciprocals are powers of two), every E2M1
    midpoint rounds to its even neighbour, the maximum is code 7, a zero is the signed zero of ``x`` (code 0 or 8).  Block scales 1.5
    and 1.75: every midpoint element is an exact tie in exact arithmetic and its code is one of the tie's two neighbours (which one is
    the approximate reciprocal's; not claimed equal across GPU architectures); every other element is exact.  Replayed eight times:
    one set of bytes."""
    dev = _device_or_skip()
    add, store, bf16, quant = FORMS[form]
    rows = 4
    x, res0, w, y = exact_operands(exact_targets(), exact_signs(rows), dev)
    k = _entry(dev, form)
    for gs in (1.0, 0.25):
        scale = scale_tensor(gs, dev)
        got = _snap(k, x, res0, w, scale)
        if bf16:
            assert _same(got["out"], y), "the exact construction: out is bitwise the targets (a failure here is the construction's, not a code's)"
        stored = scale_bytes_of_rows(got["scales"], rows)
        assert torch.equal(stored, nvfp4_scale_bytes(y, scale)), f"global scale {gs}: the block scales"
        value = stored.view(E4M3).float()
        assert torch.equal(value[:, :4], torch.tensor([1.0, 2.0, 0.125, 16.0]).mul(gs).expand(rows, 4)) and torch.equal(
            value[:, 8:10], torch.tensor([1.5, 1.75]).mul(gs).expand(rows, 2)
        )
        assert bool((stored[:, 20] == 0).all()) and bool((value[:, 21] == gs).all())
        codes = unpack_e2m1(got["codes"].cpu())
        _assert_exact_nvfp4_codes(codes, y.cpu().double(), value.double().repeat_interleave(16, dim=1), gs, rows)
        ties = assert_nvfp4_codes(got["codes"], y, stored, scale, f"{form} global scale {gs}")
        assert ties >= rows * 2 * 14, f"the tie cells were not ties ({ties} two-code elements): the construction did not place y on the midpoints"
        for _ in range(8):
            _assert_same(_snap(k, x, res0, w, scale), got, f"{form} global scale {gs}: replay")


def test_exact_cells_e4m3():
    """The exact construction under the static E4M3 form: ``out`` bitwise the targets and the codes bitwise ``e4m3(y / scale)`` --
    exact at scale 1 for E4M3 values, saturated at +-448 (``0x7E`` / ``0xFE``) at scale 2^-7, the zero's code by sign (``0x00`` /
    ``0x80``)."""
    dev = _device_or_skip()
    rows = 4
    x, res0, w, y = exact_operands(exact_targets(), exact_signs(rows), dev)
    for form in ("store-bf16-e4m3", "none-e4m3"):
        k = _entry(dev, form)
        for value in (1.0, 2.0**-7, 0.25):
            scale = scale_tensor(value, dev)
            got = _snap(k, x, res0, w, scale)
            if "out" in got:
                assert _same(got["out"], y)
            if "residual" in got:
                assert _same(got["residual"], x), "store_residual writes x"
            codes = got["codes"].view(U8).cpu()
            assert torch.equal(codes, e4m3_codes(y, scale)), f"{form} scale {value}"
            if value == 2.0**-7:
                assert bool((codes[0, 0:1] == 0x7E).all()) and bool((codes[1, 0:1] == 0xFE).all()), "6 / 2^-7 = 768 saturates at +-448"
            assert bool((codes[0, 320:336] == 0x00).all()) and bool((codes[1, 320:336] == 0x80).all()), "the zero's code carries the sign"


def _assert_rows_decided_by_construction(codes, scales, y, label):
    """What ``row_scale_operands`` decides about every row's scale and codes (``codes`` uint8 ``[rows, hidden]``, ``scales`` fp32
    ``[rows, 1]``, ``y`` the bf16 value; all on the host).  THE SCALE is the floor (the bits ``0x36924925``) for every row whose
    largest magnitude is at most the knee ``2^-9`` -- the zero rows too -- and ``fp32(max / 448)``, above the floor, from one bf16
    step over the knee.  THE CODE OF A ROW'S LARGEST ELEMENTS is 448 exactly (``0x7E`` / ``0xFE``) from one bf16 step UNDER the
    knee up (there the floor scale gives 446.25, which rounds to 448), 224 (``0x76``) at half the knee, a signed zero in a zero
    row.  No other element of a row reaches 448; beside the spike every code of its row is at most 3.5.  Every code carries the
    sign of its bf16 value."""
    names = [name for name in ROW_SCALE_ROWS for _ in range(2)]  # each row twice: positive, then negative on the live columns
    yc = y.float().cpu()
    assert codes.shape == yc.shape and scales.shape == (len(names), 1) and scales.dtype == F32, f"{label}: the premise"
    bits = scales.contiguous().view(I32).reshape(-1).tolist()
    magnitude = codes & 0x7F
    assert torch.equal(codes >> 7, torch.signbit(yc).to(U8)), f"{label}: a code carries the sign of its bf16 value"
    floor = torch.tensor(E4M3_ROW_FLOOR_BITS, dtype=I32).view(F32)
    peak_code = {"zero": 0x00, "under-the-knee": 0x76}  # every other row: 0x7E, the code of 448
    for row, name in enumerate(names):
        what = f"{label}: row {row} ({name}, {'negative' if row % 2 else 'positive'})"
        peak = ROW_SCALE_ROWS[name][1]
        assert float(yc[row].abs().max()) == peak, f"{what}: the premise, the row's largest magnitude"
        if peak <= E4M3_ROW_KNEE:
            assert bits[row] == E4M3_ROW_FLOOR_BITS, f"{what}: a row up to the knee has the floor scale, got the bits {bits[row]:#010x}"
        else:
            assert bits[row] > E4M3_ROW_FLOOR_BITS and float(scales[row, 0]) > float(floor), f"{what}: a row over the knee leaves the floor"
            assert bits[row] == int(torch.tensor(peak / 448.0, dtype=F32).view(I32)), f"{what}: the scale is fp32(max / 448)"
        largest = yc[row].abs() == peak
        want = peak_code.get(name, 0x7E)
        assert bool((magnitude[row][largest] == want).all()), f"{what}: the code of the row's largest elements is {want:#04x}"
        if name != "zero":
            assert not bool((magnitude[row][~largest] == 0x7E).any()), f"{what}: only the row's largest elements reach 448"
        if name == "spike":
            assert int(largest.sum()) == 1 and bool(largest[ROW_SCALE_SPIKE_COLUMN]), f"{what}: the premise, one spike"
            beside = codes[row][~largest].view(E4M3).float().abs()
            assert float(beside.max()) <= 3.5, f"{what}: beside the spike every code is a small one"
        assert bool((magnitude[row, :ROW_SCALE_ANCHORS] == 0).all()), f"{what}: a zero of the row is a zero's code"


@pytest.mark.host_only_test
def test_row_scale_construction_decides_the_rows_on_the_host():
    """The operands of the row cell and the suite's per-row reference, on the host (no device, no kernel): the constructed ``y``
    is a bf16 tensor whose every element is the nearest bf16 value of the fp64 normalized value on the constructed operands, far
    inside its rounding interval (a relative distance under ``2^-13``, where half a bf16 step is at least ``2^-9``), under the add
    and without it -- so a kernel inside the contract writes it bitwise; the residual the add writes is ``x`` bitwise; and the
    reference on that ``y`` shows the statements of ``_assert_rows_decided_by_construction`` (where the floor holds, where 448 is
    reached)."""
    x, residual, weight, y = row_scale_operands("cpu")
    assert x.shape == (2 * len(ROW_SCALE_ROWS), HIDDEN) and x.dtype == residual.dtype == weight.dtype == y.dtype == BF16
    y64 = y.double()
    live = y64 != 0
    for add in (True, False):
        _, _, nearest = y_bracket(x, residual, weight, add)
        assert torch.equal(nearest.view(I16), y.view(I16)), f"add={add}: the constructed y is the nearest bf16 of the fp64 value"
        v = x.double() + residual.double() if add else x.double()
        value = v * (1.0 + weight.double()) / torch.sqrt((v * v).mean(dim=1, keepdim=True) + fp32_eps())
        distance = float(((value - y64).abs()[live] / y64.abs()[live]).max())
        assert distance < 2.0**-13, f"add={add}: the fp64 value sits {distance:.3e} (relative) from its bf16 value"
    assert torch.equal(residual_reference(x, residual, True).view(I16), x.view(I16)), "x + (-0) is x, the sign of a zero included"
    codes, scales = e4m3_row_codes(y)
    assert codes.dtype == U8 and tuple(codes.shape) == tuple(y.shape)
    _assert_rows_decided_by_construction(codes, scales, y, "the reference on the constructed y")
    knee = torch.tensor(E4M3_ROW_KNEE / 448.0, dtype=F32)
    assert int(knee.view(I32)) == E4M3_ROW_FLOOR_BITS, "fp32(2^-9 / 448) IS the floor"
    assert float(torch.tensor(E4M3_ROW_FLOOR_BITS, dtype=I32).view(F32)) == float(
        torch.tensor(1.0 / (448.0 * 512.0), dtype=F32)
    ), "the floor is fp32(1 / (448 x 512))"


@pytest.mark.parametrize("form", ("add-bf16-e4m3_row", "store-bf16-e4m3_row", "none-bf16-e4m3_row"))
def test_rows_decided_by_construction_e4m3_row(form):
    """The row form on rows whose scale and largest code are decided by construction (``row_scale_operands``: zero rows, a row at
    half the knee, one bf16 step under the knee, at the knee ``2^-9``, one bf16 step over it, a plain row, a row with one spike;
    each with both signs).  ``out`` is bitwise the constructed value; the row scales and the codes are bitwise the per-row rule on
    it and show the statements of ``_assert_rows_decided_by_construction``; the residual is ``x`` bitwise under the add (the
    residual is ``-0``) and under the store.  Replayed eight times: one set of bytes."""
    dev = _device_or_skip()
    add, store, bf16, quant = FORMS[form]
    x, res0, w, y = row_scale_operands(dev)
    k = _entry(dev, form)
    got = _snap(k, x, res0, w, None)
    assert _same(got["out"], y), "the construction: out is bitwise the constructed value (a failure here is the construction's, not a code's)"
    codes, scales = got["codes"].view(U8).cpu(), got["scales"].cpu()
    want_codes, want_scales = e4m3_row_codes(y)
    assert torch.equal(scales.view(I32), want_scales.view(I32)), f"{form}: the row scales, by bit pattern"
    assert torch.equal(codes, want_codes), f"{form}: the codes"
    _assert_rows_decided_by_construction(codes, scales, y, form)
    if add or store:
        assert _same(got["residual"], x), f"{form}: the residual is x bitwise"
    for _ in range(8):
        _assert_same(_snap(k, x, res0, w, None), got, f"{form}: replay")


@pytest.mark.parametrize(
    "form, value",
    [pytest.param(form, 2.0**exponent, id=f"{form}-pow{exponent}") for form in ("add-bf16-e4m3", "add-bf16-nvfp4") for exponent in (-100, 100)],
)
def test_scale_contract_ends(form, value):
    """Both ends of the documented scale range (``2**-100 .. 2**100``) against the references.  Static E4M3: a scale of 2^-100
    saturates every non-zero element (``0x7E`` / ``0xFE``), a scale of 2^100 rounds every element to a signed zero.  NVFP4: a global
    scale of 2^100 saturates the block scales (``0x7E``) and the codes of the non-zero elements, a global scale of 2^-100 rounds
    every block scale to zero, and a zero block scale writes the codes of the signed zero.  The bf16 output and the residual do not
    depend on the scale."""
    dev = _device_or_skip()
    rows = 8
    x, res0, w = make_operands(rows, HIDDEN, dev, seed=37, kind="structured")
    k = _entry(dev, form)
    scale = scale_tensor(value, dev)
    got = _snap(k, x, res0, w, scale)
    assert_reference(form, got, x, res0, w, scale, label=f"{form} scale {value}")
    other = _snap(k, x, res0, w, scale_tensor(1.0, dev))
    _assert_same(got, other, f"{form}: the scale moves codes only", names=["out", "residual"])
    y = got["out"].float().cpu()
    nonzero = y != 0
    if form.endswith("e4m3"):
        codes = got["codes"].view(U8).cpu()
        if value < 1:
            assert bool(((codes & 0x7F) == 0x7E)[nonzero].all()), "a scale of 2^-100: every non-zero element saturates"
        else:
            assert bool(((codes & 0x7F) == 0)[nonzero].all()), "a scale of 2^100: every element rounds to a signed zero"
        assert torch.equal(codes >> 7, torch.signbit(y).to(U8)), "the code carries the sign of the bf16 value"
    else:
        stored = scale_bytes_of_rows(got["scales"], rows)
        codes = unpack_e2m1(got["codes"].cpu())
        live = (y.abs().reshape(rows, -1, 16).amax(dim=2) != 0).repeat_interleave(16, dim=1)
        if value < 1:
            assert bool((stored == 0).all()), "a global scale of 2^-100: every block scale rounds to zero"
            assert bool(((codes & 7) == 0).all()), "a zero block scale: the codes of the signed zero"
        else:
            assert bool((stored[live[:, ::16]] == 0x7E).all()), "a global scale of 2^100: the block scale of a non-zero block saturates"
            assert bool(((codes & 7) == 7)[nonzero].all()), "a global scale of 2^100: every non-zero element saturates"
        assert torch.equal((codes >> 3)[live], torch.signbit(y).to(U8)[live]), "the code carries the sign of the bf16 value"


def test_edge_rows():
    """Edge rows beside a plain one: an all-zero row (``y`` a signed zero whose sign is ``1 + w``'s, zero block scales), negative zeros,
    one dominant element, values whose squares underflow, a large in-domain row, a residual that cancels ``x`` -- each inside the same
    references (the row form: an all-zero row has the floor scale and the signed zero's codes).  Then a NaN and an infinity in two
    rows: those rows' ``out`` is non-finite, every OTHER row is byte-identical to the clean run, its row scale included (the
    non-finite rows' codes and row scales are out of contract and not asserted)."""
    dev = _device_or_skip()
    x, res0, w = edge_operands(dev)
    rows = x.shape[0]
    for form in ("add-bf16-e4m3", "add-bf16-nvfp4", "none-bf16-e4m3", "store-bf16-nvfp4", "add-bf16", "add-bf16-e4m3_row"):
        add, store, bf16, quant = FORMS[form]
        k = _entry(dev, form)
        scale = default_scale(quant, dev)
        got = _snap(k, x, res0, w, scale)
        assert_reference(form, got, x, res0, w, scale, label=f"{form} edge rows")
        out = got["out"].float().cpu()
        assert bool((out[0] == 0).all()) and torch.equal(
            torch.signbit(out[0]), torch.signbit(1.0 + w.float().cpu())
        ), "an all-zero row: signed zeros with the sign of 1 + w"
        if quant == "nvfp4":
            assert bool((scale_bytes_of_rows(got["scales"], 1) == 0).all()), "an all-zero row: zero block scales"
        if quant == "e4m3_row":
            assert got["scales"].view(I32)[:2, 0].tolist() == [E4M3_ROW_FLOOR_BITS] * 2, "a row of zeros (of either sign): the floor scale"
            assert torch.equal(got["codes"].view(U8)[:2].cpu(), torch.signbit(out[:2]).to(U8) << 7), "a row of zeros: the signed zero's code"
        bad_x = x.clone()
        bad_x[2, 77] = float("nan")
        bad_x[4, 4000] = float("inf")
        bad = _snap(k, bad_x, res0, w, scale)
        finite = torch.isfinite(bad["out"].float()).all(dim=1).cpu()
        assert finite.tolist() == [True, True, False, True, False, True, True], "a NaN or an infinity makes its own row non-finite"
        clean = [r for r in range(rows) if r not in (2, 4)]
        for name in ("out", "codes", "residual") + (("scales",) if quant == "e4m3_row" else ()):
            if name in got:
                assert _same(bad[name][clean], got[name][clean]), f"{form}: {name} of the rows beside a non-finite row"
        if quant == "nvfp4":
            assert torch.equal(scale_bytes_of_rows(bad["scales"], rows)[clean], scale_bytes_of_rows(got["scales"], rows)[clean])


def test_rows_whose_sum_of_squares_overflows_normalize_to_zeros():
    """The documented behaviour of a FINITE row whose sum of squares overflows fp32 (the entry's docstring, the operation page): the
    row's total is +infinity, its reciprocal root is zero, and the row normalizes to zeros.  Two such rows between plain ones
    (``overflow_operands``): one element of 1e20 beside zeros, whose own square overflows, and a row of +-1e18, whose squares are
    finite and whose sum overflows only in the tree.  Their ``out`` is bitwise the signed zero with the sign of ``v x (1 + w)``; the
    E4M3 codes are the zero's code with that sign; the NVFP4 block scales are zero and the codes the signed zero's; the row form's
    row scale is the floor and its codes the signed zero's; the residual is
    still bitwise ``bf16(x + residual)``, or ``x`` under the store (it is written in front of the normalization).  Every OTHER row is
    byte-identical to the call in which the two rows are zero rows, and that call is inside the references -- its rows include the
    in-domain twin, one element of 1e19 beside zeros, which stays finite and not zero: the boundary is the fp32 overflow, not the
    magnitude."""
    dev = _device_or_skip()
    x, res0, w = overflow_operands(dev)
    rows, over = x.shape[0], list(OVERFLOW_ROWS)
    others = [r for r in range(rows) if r not in over]
    largest = torch.finfo(torch.float32).max
    squares = x.cpu().double().pow(2)
    assert bool((squares.sum(dim=1)[over] > largest).all()) and bool((squares.sum(dim=1)[others] < largest).all()), "the premise: which rows overflow"
    assert float(squares[1].max()) > largest, "row 1: one square overflows on its own"
    assert float(squares[3].max()) < largest and float(squares[3].reshape(-1, 256).sum(dim=1).max()) < largest, "row 3: only the sum over the warps overflows"
    assert float(1.0 + w.float()[OVERFLOW_COLUMN]) != 0.0, "the premise of the in-domain twin: its one element has a non-zero gain"
    clean_x = x.clone()
    clean_x[over] = 0.0
    gain_negative = torch.signbit(1.0 + w.float().cpu())
    for form in ("add-bf16-e4m3", "add-bf16-nvfp4", "none-bf16-e4m3", "store-bf16-nvfp4", "add-bf16", "add-bf16-e4m3_row"):
        add, store, bf16, quant = FORMS[form]
        k = _entry(dev, form)
        scale = default_scale(quant, dev)
        got = _snap(k, x, res0, w, scale)
        clean = _snap(k, clean_x, res0, w, scale)
        assert_reference(form, clean, clean_x, res0, w, scale, label=f"{form}: the call without the overflowing rows")
        v = (x.float() + res0.float()).cpu() if add else x.float().cpu()
        negative = (torch.signbit(v) ^ gain_negative)[over]
        zeros = torch.where(negative, -32768, 0).to(I16)
        assert torch.equal(_bits(got["out"].cpu())[over], zeros), f"{form}: a row whose sum of squares overflows normalizes to signed zeros"
        if quant in ("e4m3_static", "e4m3_row"):
            assert torch.equal(got["codes"].view(U8).cpu()[over], negative.to(U8) << 7), f"{form}: the zero's E4M3 code, by sign"
        if quant == "e4m3_row":
            assert bool((got["scales"].view(I32).cpu()[over] == E4M3_ROW_FLOOR_BITS).all()), f"{form}: the floor scale"
        if quant == "nvfp4":
            assert bool((scale_bytes_of_rows(got["scales"], rows)[over] == 0).all()), f"{form}: zero block scales"
            assert torch.equal(unpack_e2m1(got["codes"].cpu())[over], negative.to(U8) << 3), f"{form}: the signed zero's E2M1 code"
        if add or store:
            assert torch.equal(_bits(got["residual"].cpu())[over], _bits(residual_reference(x, res0, add))[over]), f"{form}: the residual of an overflowing row"
        for name in ("out", "codes", "residual") + (("scales",) if quant == "e4m3_row" else ()):
            if name in got:
                assert _same(got[name][others], clean[name][others]), f"{form}: {name} of the rows beside an overflowing row"
        if quant == "nvfp4":
            assert torch.equal(scale_bytes_of_rows(got["scales"], rows)[others], scale_bytes_of_rows(clean["scales"], rows)[others])
        twin = got["out"][OVERFLOW_TWIN_ROW].float().cpu()
        assert bool(torch.isfinite(twin).all()) and float(twin[OVERFLOW_COLUMN]) != 0.0, f"{form}: the in-domain twin is finite and not zero"


def _assert_out_of_rows_whose_total_is_infinite(out, infinite, zeros, label):
    """``out`` (bf16) of rows whose total is +infinity, so whose reciprocal root is zero: a NaN at exactly the elements whose fp32
    sum is an infinity (``infinite``), bitwise the signed zero ``zeros`` (int16) at every other element."""
    out = out.detach().cpu()
    assert torch.equal(torch.isnan(out.float()), infinite), f"{label}: a NaN at exactly the elements whose sum is an infinity"
    assert torch.equal(_bits(out)[~infinite], zeros[~infinite]), f"{label}: bitwise the signed zero of v x (1 + w) at every other element"


@pytest.mark.host_only_test
def test_add_overflow_construction_decides_the_rows_on_the_host():
    """The premise of the add-overflow device cell, on the host.  Every operand of ``add_overflow_operands`` is finite; the fp32
    sum ``x + residual`` is an infinity at exactly three elements (rows 1 and 3, one of them negative) -- the three whose exact sum
    is above the largest fp32 value -- and finite at every other one, the twins' included, whose sum has a square above that
    value; the residual reference stores the infinity at those three and at the second twin's one finite sum that rounds to
    infinity as bf16.  Then the documented chain in fp32 on the host (one addition, the sum of squares, the reciprocal root, two
    multiplications, one rounding): the total of each of the four rows is +infinity and its reciprocal root zero, so the value
    is a NaN at exactly the infinite sums and bitwise the signed zero of ``v x (1 + w)`` at every other element -- the statement
    the device cell holds the kernel to."""
    x, res0, w = add_overflow_operands()
    over, twins = list(ADD_OVERFLOW_ROWS), list(ADD_OVERFLOW_TWIN_ROWS)
    first, second = ADD_OVERFLOW_COLUMNS
    largest = torch.finfo(torch.float32).max
    v = x.float() + res0.float()
    infinite, zeros = add_overflow_expectation(x, res0, w)
    assert infinite.nonzero().tolist() == [[1, first], [3, first], [3, second]], "the premise: which fp32 sums are infinite"
    assert float(v[1, first]) == float("inf") and float(v[3, first]) == float("inf") and float(v[3, second]) == float("-inf")
    exact = (x.double() + res0.double()).abs()
    assert bool((exact[infinite] > largest).all()) and bool((exact[~infinite] <= largest).all()), "the overflow is the addition's own"
    assert bool(torch.isfinite(v[twins]).all()) and bool(
        (v[twins].double().pow(2).sum(dim=1) > largest).all()
    ), "the twins: finite sums, a square that overflows"
    assert float(v[twins[0], first]) == float(torch.finfo(BF16).max) and float(v[twins[1], first]) == (2 - 2.0**-8) * 2.0**127
    stored = residual_reference(x, res0, True).float()
    assert torch.isinf(stored).nonzero().tolist() == [[1, first], [3, first], [3, second], [twins[1], first]], "where the stored residual is an infinity"
    assert torch.equal(torch.signbit(stored)[infinite], torch.signbit(v)[infinite]), "the stored infinity has the sign of the sum"
    rows = over + twins
    total = (v[rows] * v[rows]).sum(dim=1, keepdim=True)
    inv = torch.rsqrt(total / HIDDEN + torch.tensor(EPS, dtype=F32))
    assert bool((total == float("inf")).all()) and bool((inv == 0).all()), "the total of each of the four rows is +infinity and its reciprocal root zero"
    y = ((v[rows] * inv) * (1.0 + w.float())).bfloat16()
    _assert_out_of_rows_whose_total_is_infinite(y, infinite[rows], zeros[rows], "the fp32 chain on the host")
    assert not bool(infinite[twins].any()) and bool((y[2:].float() == 0).all()), "the twins normalize to zeros"


def test_rows_whose_add_overflows_are_rows_with_an_infinite_element():
    """The documented behaviour of a row of FINITE operands in which an fp32 sum ``x + residual`` overflows (the entry's docstring,
    the operation page; the forms that add).  The sum is an infinity, so the row is one WITH AN INFINITE ELEMENT, not one whose
    sum of squares overflows: the updated residual is bitwise ``bf16(x + residual)`` -- the infinity -- the row total is +infinity
    and its reciprocal root zero, and ``out`` is a NaN at exactly those elements (infinity times zero) and bitwise the signed zero
    with the sign of ``v x (1 + w)`` at every other element of the row.  The row's codes and scales are out of contract and not
    asserted.  Two such rows between plain ones (``add_overflow_operands``): one element beside zeros, and a random row with one
    element of each sign.  The twins are on the other side of the boundary -- every sum finite, a square that overflows -- and
    normalize to zeros like the rows of the cell above (the signed zero, its codes, zero block scales, the floor scale):
    ``big + 0``, and ``big + 2^119``, a finite fp32 sum that rounds to +infinity as bf16, so the STORED residual is an infinity
    and the normalized value the signed zero.  Every OTHER row is byte-identical to the call in which the four rows are zero
    rows, its row scale included, and that call is inside the references."""
    dev = _device_or_skip()
    x, res0, w = add_overflow_operands(dev)
    rows, over, twins = x.shape[0], list(ADD_OVERFLOW_ROWS), list(ADD_OVERFLOW_TWIN_ROWS)
    special = over + twins
    others = [r for r in range(rows) if r not in special]
    infinite, zeros = add_overflow_expectation(x, res0, w)
    assert (
        int(infinite[over].sum()) == 3 and bool(infinite[over].any(dim=1).all()) and not bool(infinite[twins + others].any())
    ), "the premise: which sums overflow"
    clean_x, clean_res = x.clone(), res0.clone()
    clean_x[special], clean_res[special] = 0.0, 0.0
    want_residual = _bits(residual_reference(x, res0, True))
    negative = zeros[twins] != 0
    for form in ("add-bf16-e4m3", "add-bf16-nvfp4", "add-bf16", "add-bf16-e4m3_row"):
        add, store, bf16, quant = FORMS[form]
        k = _entry(dev, form)
        scale = default_scale(quant, dev)
        got = _snap(k, x, res0, w, scale)
        clean = _snap(k, clean_x, clean_res, w, scale)
        assert_reference(form, clean, clean_x, clean_res, w, scale, label=f"{form}: the call without the four rows")
        stored = got["residual"].cpu()
        assert torch.equal(_bits(stored), want_residual), f"{form}: the residual is bitwise bf16(x + residual)"
        assert bool(torch.isinf(stored.float())[infinite].all()), f"{form}: the residual of a sum that overflows is the infinity"
        _assert_out_of_rows_whose_total_is_infinite(got["out"][special], infinite[special], zeros[special], form)
        if quant in ("e4m3_static", "e4m3_row"):
            assert torch.equal(got["codes"].view(U8).cpu()[twins], negative.to(U8) << 7), f"{form}: the twins' codes are the signed zero's"
        if quant == "e4m3_row":
            assert bool((got["scales"].view(I32).cpu()[twins] == E4M3_ROW_FLOOR_BITS).all()), f"{form}: the twins' scale is the floor"
        if quant == "nvfp4":
            assert bool((scale_bytes_of_rows(got["scales"], rows)[twins] == 0).all()), f"{form}: the twins' block scales are zero"
            assert torch.equal(unpack_e2m1(got["codes"].cpu())[twins], negative.to(U8) << 3), f"{form}: the twins' codes are the signed zero's"
        for name in ("out", "codes", "residual") + (("scales",) if quant == "e4m3_row" else ()):
            if name in got:
                assert _same(got[name][others], clean[name][others]), f"{form}: {name} of the rows beside a row whose add overflows"
        if quant == "nvfp4":
            assert torch.equal(scale_bytes_of_rows(got["scales"], rows)[others], scale_bytes_of_rows(clean["scales"], rows)[others])


def _outs(cfg, rows, dev, extra=3):
    """Caller-owned outputs of a form filled with sentinel bytes: ``extra`` rows taller than the call (and one more scale tile) when
    ``extra`` is not zero, exactly the call's shapes otherwise.  The row form's ``scales`` is fp32 ``[rows + extra, 1]``."""
    outs = {}
    if cfg.BF16_OUT:
        outs["out"] = torch.full((rows + extra, cfg.HIDDEN), 0x5A5A, dtype=I16, device=dev).view(BF16)
    if cfg.QUANT == "e4m3_static" or cfg.ROW_SCALE:
        outs["codes"] = torch.full((rows + extra, cfg.HIDDEN), 0xA5, dtype=U8, device=dev).view(E4M3)
    if cfg.ROW_SCALE:
        outs["scales"] = torch.full((rows + extra, kcfg.ROW_SCALE_BYTES), 0xA5, dtype=U8, device=dev).view(F32)
    if cfg.QUANT == "nvfp4":
        outs["codes"] = torch.full((rows + extra, cfg.HIDDEN // 2), 0xA5, dtype=U8, device=dev)
        outs["scales"] = torch.full((kcfg.scale_rows(rows) + (128 if extra else 0), cfg.HIDDEN // 16), 0xA5, dtype=U8, device=dev).view(E4M3)
    return outs


@pytest.mark.parametrize("form", ("add-bf16-nvfp4", "store-bf16-e4m3", "none-bf16", "add-nvfp4", "add-bf16-e4m3_row"))
def test_output_ownership_per_output(form):
    """Ownership is per output: for EVERY non-empty subset of the form's outputs given by the caller, the returned tuple holds the
    caller's tensors (as given: the same object, never re-sliced) in those slots and the entry-owned buffers of this row count in the
    others; the bytes are those of the all-entry-owned run; a caller-owned output's rows past the call (the row form's row scales
    included) and the pad rows of a caller-owned NVFP4 scale buffer keep the caller's bytes; an entry-owned buffer is not touched
    by a call that owns that slot; ``x``, ``weight`` and ``scale`` are unmodified."""
    import itertools

    dev = _device_or_skip()
    rows = 5
    k = make_entry(dev, form)
    cfg = k.cfg
    x, res0, w = make_operands(rows, HIDDEN, dev, seed=31)
    scale = default_scale(cfg.QUANT, dev)
    keep = (x.clone(), w.clone(), None if scale is None else scale.clone())
    base = _snap(k, x, res0, w, scale)
    owned = k.outputs(rows)
    names = entry.produced_slots(cfg)
    assert set(owned) == set(names) and tuple(n for n in entry.OUTPUT_SLOTS if n in owned) == names
    other_x, other_res, _ = make_operands(rows, HIDDEN, dev, seed=77)
    live = None if cfg.QUANT != "nvfp4" else scale_bytes_layout_mask(kcfg.scale_rows(rows) + 128, rows).to(dev)
    for count in range(1, len(names) + 1):
        for subset in itertools.combinations(names, count):
            mine = {name: t for name, t in _outs(cfg, rows, dev).items() if name in subset}
            before = {name: _bits(t).clone() for name, t in owned.items()}
            residual = other_res.clone() if (cfg.ADD or cfg.STORE_RESIDUAL) else None
            _launch(k, other_x, residual, w, scale, **mine)  # other operands into the caller's buffers: an entry-owned slot it OWNS stays as it was
            torch.cuda.synchronize()
            for name in subset:
                assert torch.equal(_bits(owned[name]), before[name]), f"{subset}: the call wrote the entry-owned {name} although the caller owns that slot"
            residual = res0.clone() if (cfg.ADD or cfg.STORE_RESIDUAL) else None
            result = dict(zip(entry.OUTPUT_SLOTS, _launch(k, x, residual, w, scale, **mine)))
            torch.cuda.synchronize()
            for name in entry.OUTPUT_SLOTS:
                if name not in names:
                    assert result[name] is None, f"{name}: a slot the form does not produce is None"
                elif name in subset:
                    assert result[name] is mine[name], f"{name}: the caller's tensor comes back as given"
                else:
                    assert result[name] is owned[name]
            for name in names:
                if name == "scales" and cfg.QUANT == "nvfp4":
                    got = scale_bytes_of_rows(result[name], rows)
                    assert torch.equal(got, scale_bytes_of_rows(base[name], rows)), f"{subset}: the live rows' scale bytes"
                    if name in subset:
                        flat = result[name].view(U8).reshape(-1)
                        assert bool((flat[~live] == 0xA5).all()), "the kernel writes the LIVE rows' scale bytes only: pad rows keep the caller's bytes"
                else:
                    assert _same(result[name][:rows], base[name]), f"{subset}: {name}"
                    if name in subset:
                        tail = _bits(result[name])[rows:]
                        assert bool((tail == (0x5A5A if result[name].dtype == BF16 else 0xA5)).all()), f"{name}: rows past the call are never written"
            if residual is not None:
                assert _same(residual, base["residual"])
    for now, was in zip((x, w, scale), keep):
        if now is not None:
            assert torch.equal(
                now.view(I16 if now.dtype == BF16 else torch.int32), was.view(I16 if was.dtype == BF16 else torch.int32)
            ), "the inputs are unmodified"


def test_caller_owned_scales_keep_the_owners_bytes_past_the_live_rows():
    """The documented contract of a caller-owned ``scales`` buffer across row counts: after a call at 130 rows, a call at 3 rows into
    the SAME buffer rewrites the bytes of rows 0 .. 2 only -- rows 3 .. 129 still hold the first call's bytes (the kernel writes live
    rows only; the owner clears the buffer when the row count shrinks).  The entry-owned buffers are per row count and show zeros."""
    dev = _device_or_skip()
    k = make_entry(dev, "none-bf16-nvfp4")
    x, _, w = make_operands(130, HIDDEN, dev, seed=41)
    scale = scale_tensor(37.0, dev)
    mine = torch.zeros(256, HIDDEN // 16, dtype=E4M3, device=dev)
    k(x, None, w, scale, scales=mine)
    torch.cuda.synchronize()
    first = scale_bytes_of_rows(mine, 130).clone()
    assert int((first != 0).sum()) > 100 * 320, "the first call wrote scales for 130 rows"
    other_x, _, _ = make_operands(3, HIDDEN, dev, seed=42)
    _, _, returned = k(other_x, None, w, scale, scales=mine)
    torch.cuda.synchronize()
    assert returned is mine
    after = scale_bytes_of_rows(mine, 130)
    assert torch.equal(after[3:], first[3:]), "rows past the second call's live rows keep the first call's bytes"
    assert not torch.equal(after[:3], first[:3]), "the live rows were rewritten"
    _, _, owned = k(other_x, None, w, scale)
    torch.cuda.synchronize()
    assert tuple(owned.shape) == (128, HIDDEN // 16) and torch.equal(scale_bytes_of_rows(owned, 3), after[:3])
    pad = ~scale_bytes_layout_mask(128, 3)
    assert bool((owned.view(U8).cpu().reshape(-1)[pad] == 0).all()), "the entry-owned buffer of 3 rows is zero past its live rows"


def test_caller_owned_row_scales_in_a_transposed_layout_get_the_bytes_of_the_plain_layout():
    """The row form's ``scales`` as the transpose of a ``[1, n]`` tensor (``[n, 1]``, strides ``(1, n)``: contiguous, aligned, a
    last stride that is not one) is served like the plain ``[n, 1]`` layout: a launch writes the same scale bytes into it -- at
    the call's row count and into a taller buffer, whose rows past the call keep the caller's bytes -- the tensor comes back as
    given, and the codes, the bf16 value and the residual do not notice the layout."""
    dev = _device_or_skip()
    rows, word = 3, 0xA5A5A5A5 - (1 << 32)
    x, res0, w = make_operands(rows, HIDDEN, dev, seed=31)
    for form in ("add-bf16-e4m3_row", "none-e4m3_row"):
        k = _entry(dev, form)
        plain = _snap(k, x, res0, w, None, scales=torch.full((rows, 1), word, dtype=I32, device=dev).view(torch.float32))
        assert _same(plain["scales"], _snap(k, x, res0, w, None)["scales"]), f"{form}: the plain caller-owned layout holds the entry-owned bytes"
        for tall in (rows, rows + 5):
            mine = _transposed_row_scales(tall, dev, word)
            assert mine.is_contiguous() and tuple(mine.stride()) == (1, tall) and mine.data_ptr() % entry.ALIGN_BYTES == 0
            residual = res0.clone() if k.cfg.ADD else None
            got = dict(zip(entry.OUTPUT_SLOTS, _launch(k, x, residual, w, None, scales=mine)))
            torch.cuda.synchronize()
            assert got["scales"] is mine, f"{form}: the caller's tensor comes back as given"
            words = mine.view(I32)[:, 0]
            assert torch.equal(words[:rows], plain["scales"].view(I32)[:, 0]), f"{form}: the scale bytes of the plain layout ({tall} rows tall)"
            assert bool((words[rows:] == word).all()), f"{form}: rows past the call keep the caller's bytes"
            for name in ("out", "codes"):
                if got[name] is not None:
                    assert _same(got[name], plain[name]), f"{form}: {name} does not depend on the layout of scales"
            if residual is not None:
                assert _same(residual, plain["residual"]), f"{form}: the residual does not depend on the layout of scales"


@pytest.mark.parametrize("rows", (1, 17, 160, 1024))
@pytest.mark.parametrize("quant", (None, "e4m3_static", "nvfp4", "e4m3_row"))
def test_bit_neutral_arms_write_the_default_bytes(quant, rows):
    """What never changes a byte: the launch arms (wait; wait + release) against the plain launch; writing the bf16 value or not;
    storing ``x`` to the residual or not.  The launch arms run behind torch copies on the same stream that rewrite ``x`` and the
    residual right before the launch.  Such a copy never releases its dependents, so the kernel starts only after it has completed:
    this cell shows that an arm's bytes are the plain launch's, and nothing about WHERE the wait sits.  The wait's position is pinned
    in the kernel's text by the rendering cell (``_assert_wait_position``) and on a device by
    ``test_wait_holds_every_read_behind_a_predecessor_that_released_early``.  The release has no dependent in this cell (inert here;
    a later cell gives it one).  Over the four quant parameters the cell launches every one of the twenty-one forms under every one
    of the three launch arms."""
    dev = _device_or_skip()
    tail = {None: "", "e4m3_static": "-e4m3", "nvfp4": "-nvfp4", "e4m3_row": "-e4m3_row"}[quant]
    scale = default_scale(quant, dev)
    xs, rs, w = make_operands(rows, HIDDEN, dev, seed=51 + rows)
    stale_x, stale_r, _ = make_operands(rows, HIDDEN, dev, seed=52 + rows)
    for mode in ("add", "store", "none"):
        base_form = f"{mode}-bf16{tail}"
        base = _snap(_entry(dev, base_form), xs, rs, w, scale)
        for arm, arm_id in zip(LAUNCH_ARMS[1:], LAUNCH_ARM_IDS[1:]):
            k = _entry(dev, base_form, arm)
            x, residual = stale_x.clone(), stale_r.clone()
            _launch(k, x, residual, w, scale)  # warm (compile outside the measured sequence), on the stale values
            x.copy_(xs)  # stream predecessors that write the operands: ordinary copies, complete before this launch starts
            residual.copy_(rs)
            out, codes, scales = _launch(k, x, residual, w, scale)
            torch.cuda.synchronize()
            got = {n: t for n, t in dict(out=out, codes=codes, scales=scales).items() if t is not None}
            if mode != "none":
                got["residual"] = residual
            _assert_same(got, base, f"{base_form} {arm_id} rows {rows}")
        if quant is not None:  # the form without the bf16 value writes the same residual, codes and scales, under every launch arm
            for arm, arm_id in zip(LAUNCH_ARMS, LAUNCH_ARM_IDS):
                lean = _snap(_entry(dev, f"{mode}{tail}", arm), xs, rs, w, scale)
                _assert_same(lean, base, f"{mode}{tail} {arm_id} against {base_form} rows {rows}", names=list(lean))
    stored = _snap(_entry(dev, f"store-bf16{tail}"), xs, rs, w, scale)
    plain = _snap(_entry(dev, f"none-bf16{tail}"), xs, rs, w, scale)
    _assert_same(stored, plain, f"store against none rows {rows}", names=list(plain))
    assert _same(stored["residual"], xs), "store_residual writes x bitwise"


def test_release_overlaps_a_dependent_without_changing_bytes():
    """The release with a dependent on the stream: the step built with ``pdl=True`` (wait + release) followed by a launch that carries
    the programmatic-stream-serialization attribute, waits, and copies the step's ``out`` and ``codes`` (``pdl_dependent_copy.py``).
    The dependent may start while the step runs; its wait holds its reads.  Eager and captured in a CUDA graph, at 1 and 32 rows: the
    copied bytes are those of the plain step."""
    dev = _device_or_skip()
    from pdl_dependent_copy import DependentCopy

    copy = DependentCopy(dev)
    form = "add-bf16-e4m3"
    k = make_entry(dev, form, (True, None))
    assert k.cfg.PDL and k.cfg.PDL_RELEASE
    scale = scale_tensor(0.02, dev)
    for rows in (1, 32):
        x, res0, w = make_operands(rows, HIDDEN, dev, seed=61 + rows)
        want = _snap(_entry(dev, form), x, res0, w, scale)
        k.compile(rows)
        out_copy = torch.zeros(rows, HIDDEN, dtype=BF16, device=dev)
        codes_copy = torch.zeros(rows, HIDDEN, dtype=E4M3, device=dev)
        residual = res0.clone()

        def chain():
            out, codes, _ = k(x, residual, w, scale)
            copy(out, out_copy)
            copy(codes, codes_copy)

        chain()  # eager (also compiles the dependent)
        torch.cuda.synchronize()
        got = dict(out=out_copy, codes=codes_copy, residual=residual)
        _assert_same(got, want, f"eager chain rows {rows}")
        for t in (out_copy, codes_copy):
            _bits(t).fill_(0)
        residual.copy_(res0)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                chain()
            for _ in range(3):
                for t in (out_copy, codes_copy):
                    _bits(t).fill_(0)
                residual.copy_(res0)
                graph.replay()
                torch.cuda.synchronize()
                _assert_same(got, want, f"captured chain rows {rows}")
        finally:
            graph.reset()  # a test-owned graph is reset before the cell ends, also when it fails


def test_wait_holds_every_read_behind_a_predecessor_that_released_early():
    """The POSITION of the dependent-launch wait, on a device.  The stream predecessor is a launch that releases its dependents as
    its FIRST statement and only then writes ``x`` and the residual (``pdl_dependent_copy.EarlyReleaseWriter``: one thread block
    walks 1024 rows of both in many passes, of which only the last leaves the written values -- far longer than a launch needs to
    start).  The step's kernel therefore STARTS while its operands hold other bytes, and its wait is the only thing that holds its
    reads.

    The positive control comes first: a dependent WITHOUT a wait copies the buffer's last row behind the same writer and must read
    other bytes than the written ones, launched eagerly and replayed from a CUDA graph.  Only behind that observation does a pass
    of the step show anything; where the early start does not reproduce at all, the cell SKIPS (a coverage gap, not a pass), and
    either outcome is one line of the run's "measured" section.

    Then the step, in the wait and the wait + release arm, for a form that reads ``x`` and the residual, a form that reads ``x``
    and stores it, and a row form (two reductions over the block behind the wait; no scale in front of it), eager and captured:
    the residual and every output are bitwise those of the plain step on the written values.  A
    kernel that read ``x`` or the residual in front of its wait fails here in every row of its first scheduling wave.  The eager
    launches are WARM ones: the first launch of a freshly compiled kernel returns to the host only when the work in flight on the
    stream has completed, so it never starts early and would show nothing.  Every launch is compared before the cell fails, so a
    failure names each arm and mode that differs."""
    dev = _device_or_skip()
    import frost_routing
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    rows = WAVE_ROWS
    xs, rs, w = make_operands(rows, HIDDEN, dev, seed=67)
    stale_x, stale_r, _ = make_operands(rows, HIDDEN, dev, seed=68)
    new, stale = torch.cat([xs, rs]), torch.cat([stale_x, stale_r])
    buf = stale.clone()  # ONE allocation -- x its first rows, the residual its last -- so ONE predecessor writes both operands
    x, residual = buf[:rows], buf[rows:]
    writer, unwaited = EarlyReleaseWriter(dev), DependentCopy(dev, wait=False)
    seen = torch.zeros(HIDDEN, dtype=BF16, device=dev)

    def control():
        writer(new, buf)
        unwaited(buf[-1], seen)  # no wait: it reads whatever the last row holds when it starts

    def early_starts(run):
        """How many of four runs of the control read other bytes than the written ones (the dependent started in front of the write)."""
        count = 0
        for _ in range(4):
            buf.copy_(stale)
            _bits(seen).fill_(0)
            torch.cuda.synchronize()  # an idle stream: the writer is the dependent's only predecessor in flight
            run()
            torch.cuda.synchronize()
            assert _same(buf, new), "the writer leaves the written bytes"
            count += int(not _same(seen, new[-1]))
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
    key = "add + RMSNorm + quantize decode step, the wait behind an early-releasing predecessor"
    seen_text = f"the control (a dependent without a wait) read other bytes than the written ones in {eager} of 4 eager launches and {captured} of 4 replays"
    if eager + captured == 0:
        frost_routing.measured(key, f"NOT COMPARED: {seen_text} -- the early start did not reproduce on this device")
        pytest.skip(f"{seen_text}: the early start did not reproduce on this device (a coverage gap, not a pass)")
    compared, differing = 0, []
    for form in ("add-bf16-e4m3", "store-bf16-nvfp4", "add-e4m3_row"):
        scale = default_scale(FORMS[form][3], dev)
        want = _snap(_entry(dev, form), xs, rs, w, scale)
        for arm, arm_id in zip(LAUNCH_ARMS[1:], LAUNCH_ARM_IDS[1:]):
            k = _entry(dev, form, arm)
            k.compile(rows)
            outs = _outs(k.cfg, rows, dev, extra=0)
            got = dict(outs, residual=residual)

            def chain():
                writer(new, buf)  # releases at its entry, then writes x and the residual
                _launch(k, x, residual, w, scale, **outs)  # may start at once; every read of x / the residual is behind its wait

            def restore():
                buf.copy_(stale)
                for t in outs.values():
                    _bits(t).fill_(0)
                torch.cuda.synchronize()  # an idle stream: the writer is the step's only predecessor in flight

            def compare(label):
                nonlocal compared
                torch.cuda.synchronize()
                compared += 1
                try:
                    _assert_same(got, want, f"{form} {arm_id}, {label}")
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


def test_chain_of_two_steps_writes_the_bytes_of_the_plain_pair():
    """Two steps back to back on one stream, as a decode chain has them.  The first (no residual, bf16 out; wait + release) writes a
    caller-owned ``out`` and releases its dependents directly behind its own wait, so the second (``pdl=True``), which takes that
    buffer as its ``x``, may start while the first still runs; the second's wait holds its reads and the first's release obligation
    is met.  At 1024 rows (more than one scheduling wave of either), for two forms of the second step in both waiting arms, eager and
    captured in a CUDA graph: the link buffer, the residual and every output are bitwise those of the two plain steps run one after
    the other.  A functional chain: it shows the pair's bytes, not the wait's position (the cell above and the rendering cell do)."""
    dev = _device_or_skip()
    rows = WAVE_ROWS
    xa, rs, wa = make_operands(rows, HIDDEN, dev, seed=73)
    _, _, wb = make_operands(1, HIDDEN, dev, seed=74)
    first = _entry(dev, "none-bf16", (True, None))
    assert first.cfg.PDL and first.cfg.PDL_RELEASE
    first.compile(rows)
    mid = _snap(_entry(dev, "none-bf16"), xa, rs, wa, None)["out"]
    link = torch.zeros(rows, HIDDEN, dtype=BF16, device=dev)  # caller-owned: the first step's out IS the second step's x
    residual = rs.clone()
    for form in ("add-bf16-e4m3", "add-nvfp4"):
        scale = scale_tensor(0.02 if FORMS[form][3] == "e4m3_static" else 37.0, dev)
        want = dict(_snap(_entry(dev, form), mid, rs, wb, scale), link=mid)
        for arm, arm_id in zip(LAUNCH_ARMS[1:], LAUNCH_ARM_IDS[1:]):
            second = _entry(dev, form, arm)
            second.compile(rows)
            outs = _outs(second.cfg, rows, dev, extra=0)
            got = dict(outs, residual=residual, link=link)

            def chain():
                first(xa, None, wa, None, out=link)
                _launch(second, link, residual, wb, scale, **outs)

            def restore():
                residual.copy_(rs)
                for t in (link, *outs.values()):
                    _bits(t).fill_(0)

            restore()
            chain()
            torch.cuda.synchronize()
            _assert_same(got, want, f"none-bf16 -> {form} {arm_id}: eager chain")
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    chain()
                for _ in range(3):
                    restore()
                    graph.replay()
                    torch.cuda.synchronize()
                    _assert_same(got, want, f"none-bf16 -> {form} {arm_id}: captured chain")
            finally:
                graph.reset()


@pytest.mark.parametrize("form", ("add-bf16-nvfp4", "add-bf16-e4m3_row"))
def test_one_compile_serves_every_row_count(form, monkeypatch):
    """Compiled once without an operand, the entry launches every row count -- entry-owned and caller-owned outputs, a 0-d and a
    ``[1]`` scale (where the form takes one), a ``[hidden]`` and a ``[1, hidden]`` weight -- with compilation FORBIDDEN (Rule 4:
    the row count is a runtime argument, never a key).  The row form's fp32 row scales, entry-owned and caller-owned, are bound
    as four bytes per row: the one-row call takes the kernel compiled without an operand like every other row count."""
    dev = _device_or_skip()
    nvfp4 = FORMS[form][3] == "nvfp4"
    k = make_entry(dev, form)
    k.compile()
    assert len(k.compiled) == 1 and set(k.buffers) == {1}
    import cutlass.cute as cute

    def forbidden(*args, **kwargs):
        raise AssertionError("a warm call compiled")

    monkeypatch.setattr(cute, "compile", forbidden)
    xs, rs, w = make_operands(max(ROWS), HIDDEN, dev, seed=71)
    scale = scale_tensor(37.0, dev) if nvfp4 else None
    for rows in ROWS:
        x, res0 = xs[:rows], rs[:rows]
        got = _snap(k, x, res0, w, scale)
        assert_reference(form, got, x, res0, w, scale, label=f"rows {rows} after one compile")
        zero_d = scale_tensor(37.0, dev, zero_d=True) if nvfp4 else None
        _assert_same(_snap(k, x, res0, w.reshape(1, HIDDEN), zero_d), got, f"rows {rows}: a [1, hidden] weight (and a 0-d scale where the form takes one)")
        mine = {name: t for name, t in _outs(k.cfg, rows, dev, extra=0).items()}
        mine["scales"].view(U8).zero_()
        theirs = _snap(k, x, res0, w, scale, **mine)
        live = {n: (kcfg.scale_rows(rows) if (n == "scales" and nvfp4) else rows) for n in theirs}
        _assert_same({n: t[: live[n]] for n, t in theirs.items()}, got, f"rows {rows}: caller-owned outputs")
    k.compile(3)  # a second compile() is a no-op for the kernel
    assert len(k.compiled) == 1 and set(k.buffers) == set(ROWS)


def test_compile_declines_a_dsl_below_the_floor_before_the_kernel_is_built(monkeypatch):
    dev = _device_or_skip()
    from cudnn.frost import buffers

    k = make_entry(dev, "add-bf16")
    x, res0, w = make_operands(1, HIDDEN, dev)
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.7.1")))
    with pytest.raises(NotImplementedError, match="requires nvidia-cutlass-dsl >= 4.8.0; found 4.7.1"):
        k.compile(1)
    with pytest.raises(NotImplementedError, match="found 4.7.1"):
        k(x, res0.clone(), w, None)
    assert not k.compiled


def test_graph_capture_replays_bitwise_with_eager():
    """Several layers' launches of four forms captured into one CUDA graph after ``compile(rows)``: the replay is bitwise the eager
    run, and after the operands and the scale change IN PLACE the replay is bitwise a fresh eager run on the new values (every tensor
    is a launch argument: the graph holds pointers, never values; the row form's layer has no scale and its row scales follow its
    operands).  The residual is in / out, so it is restored before every run."""
    dev = _device_or_skip()
    rows = 6
    forms = ("add-bf16-e4m3", "add-nvfp4", "add-bf16-e4m3", "store-bf16-nvfp4", "add-e4m3_row")
    entries = [_entry(dev, form, (True, None)) for form in forms]
    for k in entries:
        k.compile(rows)
    layers = [make_operands(rows, HIDDEN, dev, seed=100 + i, kind="structured" if i == 1 else "random") for i in range(len(forms))]
    scales = [scale_tensor(v, dev) for v in (0.02, 37.0, 1.0, 0.25)] + [None]
    residuals = [r.clone() for _, r, _ in layers]
    outs = [_outs(k.cfg, rows, dev, extra=0) for k in entries]

    def eager():
        results = []
        for k, (x, r, w), s in zip(entries, layers, scales):
            results.append(_snap(k, x, r, w, s))
        return results

    want = eager()
    graph = torch.cuda.CUDAGraph()

    def replay():
        for (_, r, _), res, o in zip(layers, residuals, outs):
            res.copy_(r)
            for name, t in o.items():
                _bits(t).fill_(0 if name == "scales" else 0x55)
        graph.replay()
        torch.cuda.synchronize()
        return [dict(o, **({"residual": res} if (k.cfg.ADD or k.cfg.STORE_RESIDUAL) else {})) for k, res, o in zip(entries, residuals, outs)]

    try:
        with torch.cuda.graph(graph):
            for k, (x, _, w), s, res, o in zip(entries, layers, scales, residuals, outs):
                _launch(k, x, res, w, s, **o)
        for _ in range(3):
            for got, ref in zip(replay(), want):
                _assert_same(got, ref, "graph replay bitwise with eager")
        for i, (x, r, w) in enumerate(layers):  # new values in the same storage
            nx, nr, nw = make_operands(rows, HIDDEN, dev, seed=500 + i)
            x.copy_(nx)
            r.copy_(nr)
            w.copy_(nw)
            if scales[i] is not None:
                scales[i].fill_((1.0, 0.25, 0.02, 37.0)[i])
        got_all = [{n: t.clone() for n, t in got.items()} for got in replay()]
        for got, ref in zip(got_all, eager()):
            _assert_same(got, ref, "the replay reads the operands' current values")
    finally:
        graph.reset()


def test_warm_call_allocates_nothing_and_never_synchronizes():
    """Rules 1 and 3 on the warm path: with caller-owned outputs and with entry-owned outputs of a row count that was already called,
    three calls allocate no device memory, and a call under ``set_sync_debug_mode('error')`` raises nothing (no device read reaches
    the host; ``scale``'s value is never fetched)."""
    dev = _device_or_skip()
    rows = 8
    k = make_entry(dev, "add-bf16-nvfp4", (True, None))
    x, res0, w = make_operands(rows, HIDDEN, dev, seed=81)
    scale = scale_tensor(37.0, dev)
    mine = _outs(k.cfg, rows, dev, extra=0)
    mine["scales"].view(U8).zero_()
    residual = res0.clone()
    want = _snap(k, x, res0, w, scale)
    _launch(k, x, residual, w, scale, **mine)
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(3):
            residual.copy_(res0)
            _launch(k, x, residual, w, scale, **mine)
            residual.copy_(res0)
            _launch(k, x, residual, w, scale)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == allocated, "a warm call allocated device memory"
    _assert_same(dict(mine, residual=residual), want, "the warm calls' bytes")


# The initialization of an entry-owned set is stream work of the stream that allocated it (Rule 5; ``cudnn.frost.init_order``).
# The cells below park a stream behind a delay kernel, allocate a row count's set on it (``compile(rows)`` / ``outputs(rows)``)
# and launch from ANOTHER stream while that work is still queued -- into the set by default, into the set passed back (whole, one
# tensor, a view), into slices of another row count's set, from another entry, into a set bound as ``residual``.  The form has
# all three outputs: ``out`` and ``codes`` uninitialized, ``scales`` zero-filled.  ``init_order_schedules`` says what every such
# cell must do (a warm entry, a side stream with a handle of its own, pooled blocks, the marker, settled records).
ORDER_FORM = "none-bf16-nvfp4"


def _ready_outs(k, rows, dev):
    """Caller-owned outputs of exactly the call's shapes, the scale bytes zero: also the blocks of the set's sizes."""
    mine = _outs(k.cfg, rows, dev, extra=0)
    if "scales" in mine:
        mine["scales"].view(U8).zero_()
    return mine


def _warm_entry_and_reference(dev, rows, seed, arm=(None, None), form=ORDER_FORM):
    """A fresh entry warmed by a real one-row launch, operands of ``rows`` rows, and their bytes written into READY caller-owned
    outputs, held to the suite's reference: ``(entry, (x, residual, weight, scale), want)``."""
    k = make_entry(dev, form, arm)
    x, res0, w = make_operands(rows, HIDDEN, dev, seed=seed)
    scale = scale_tensor(37.0, dev)
    _snap(k, x[:1], res0[:1], w, scale)
    want = _snap(k, x, res0, w, scale, **_ready_outs(k, rows, dev))
    assert_reference(form, want, x, res0, w, scale, label=f"rows {rows}: caller-owned outputs")
    return k, (x, res0, w, scale), want


def _overlapping(k, ops, marker, **outs):
    """One call while ``marker`` is pending -- it may not wait on the host -- then a device synchronize: the outputs by slot."""
    got = _launch(k, *ops, **outs)
    assert not marker.query(), "the call did not overlap the pending work (or it waited on the host)"
    torch.cuda.synchronize()
    return {name: t for name, t in zip(entry.OUTPUT_SLOTS, got) if t is not None}


@pytest.mark.usefixtures("settled_records")
@pytest.mark.parametrize("arm, arm_id", list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS)), ids=LAUNCH_ARM_IDS)
def test_warm_launch_waits_for_an_initialization_pending_on_another_stream(arm, arm_id):
    """``compile(rows)`` on a side stream behind a delay, the call on the original stream: the launch is ordered behind the
    set's zero-fill although the host does not wait.  Every byte is that of ready caller-owned outputs; unordered, the kernel's
    block scales are written first and the delayed zero-fill erases every live scale byte."""
    dev = _device_or_skip()
    rows = 7
    k, ops, want = _warm_entry_and_reference(dev, rows, 131, arm)
    pending = park(pooled(dev, lambda: _ready_outs(k, rows, dev)), lambda: k.compile(rows))
    got = _overlapping(k, ops, pending)
    assert all(got[name] is t for name, t in k.outputs(rows).items())
    _assert_same(got, want, f"{arm_id}: entry-owned outputs initialized on another stream")


@pytest.mark.usefixtures("settled_records")
def test_warm_launch_on_a_side_stream_waits_for_an_initialization_pending_on_the_original_stream():
    """The roles of the streams exchanged: ``compile(rows)`` on the original stream behind a delay, the call on a side stream."""
    dev = _device_or_skip()
    rows = 7
    k, ops, want = _warm_entry_and_reference(dev, rows, 132, (True, None))
    original = pooled(dev, lambda: _ready_outs(k, rows, dev), torch.cuda.current_stream(dev))
    pending = park(original, lambda: k.compile(rows))
    with torch.cuda.stream(side_stream(dev)):
        got = _overlapping(k, ops, pending)
    _assert_same(got, want, "entry-owned outputs initialized on the original stream, written on a side stream")


@pytest.mark.usefixtures("settled_records")
def test_captured_call_waits_on_the_host_for_a_pending_initialization_and_for_nothing_else():
    """``compile(rows)`` on a side stream behind a delay, then a RAW capture on a stream of the cell's own
    (``torch.cuda.graph`` synchronizes the device when it is entered, which hides the schedule) and a replay at once.  A
    capturing stream cannot wait for an event recorded outside the capture, so the captured call waits for that ONE event on
    the host: the initialization is complete when the capture ends, unrelated work on a third stream is still pending, and
    both replays -- the second on new operand values -- write the bytes of ready caller-owned outputs."""
    dev = _device_or_skip()
    rows = 6
    k, (x, res0, w, scale), want = _warm_entry_and_reference(dev, rows, 133, (True, None))
    side = pooled(dev, lambda: _ready_outs(k, rows, dev))
    third = side_stream(dev, side)
    unrelated = park(third, cycles=4 * DELAY)
    pending = park(side, lambda: k.compile(rows))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(side_stream(dev, side, third)):
            graph.capture_begin()
            try:
                got = dict(zip(entry.OUTPUT_SLOTS, _launch(k, x, res0, w, scale)))
            finally:
                graph.capture_end()
        left_pending, synchronized_more = not pending.query(), unrelated.query()
        graph.replay()
        torch.cuda.synchronize()
        _assert_same(got, want, "replay 1, launched as soon as the capture ended")
        x.copy_(make_operands(rows, HIDDEN, dev, seed=134)[0])
        want = _snap(k, x, res0, w, scale, **_ready_outs(k, rows, dev))
        graph.replay()
        torch.cuda.synchronize()
        _assert_same(got, want, "replay 2, on new operand values")
        assert not left_pending, "the captured call left the initialization pending"
        assert not synchronized_more, "the captured call waited for more than the initialization's event"
    finally:
        graph.reset()


@pytest.mark.usefixtures("settled_records")
def test_warm_call_does_nothing_for_an_initialization_that_is_complete(monkeypatch):
    """Every flow reaches "no record": the default flow (the first call compiles and allocates the one-row set) has none left
    after its warm-up, and a record of a set is dropped by the first call that sees it complete -- one with caller-owned
    outputs too.  Then the warm path is what it was: calls on the original stream and on the stream that initialized the set,
    with entry-owned and with caller-owned outputs, allocate no device memory, raise nothing under
    ``set_sync_debug_mode('error')``, read or wait for no event and no stream, and do not enter the ordering step."""
    dev = _device_or_skip()
    rows = 8
    k, ops, want = _warm_entry_and_reference(dev, rows, 135, (True, None))
    side = pooled(dev, lambda: _ready_outs(k, rows, dev))
    pending = park(side, lambda: k.compile(rows))
    got = _overlapping(k, ops, pending)
    _assert_same(got, want, "the call that met the pending initialization")
    mine = _ready_outs(k, rows, dev)
    _launch(k, *ops, **mine)  # caller-owned outputs: the call writes no entry-owned byte and still drops what is complete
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
            _launch(k, *ops)
            with torch.cuda.stream(side):
                _launch(k, *ops)
            _launch(k, *ops, **mine)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    monkeypatch.undo()
    torch.cuda.synchronize()
    assert not touched, f"a warm call behind a complete initialization touched {sorted(set(touched))}"
    assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == allocated, "a warm call allocated device memory"
    _assert_same(got, want, "the warm calls' bytes")


@pytest.mark.usefixtures("settled_records")
def test_row_counts_initialized_on_two_streams_are_ordered_one_by_one():
    """Two row counts, each set initialized on its own parked stream; the second is parked for longer.  The first row count is
    launched while both are pending and again after ITS initialization completed; the second is launched afterwards, while its
    own initialization is still pending: its launch still waits for it (the completion of one set says nothing about another)."""
    dev = _device_or_skip()
    first, second = 5, 9
    k, (x, res0, w, scale), want_second = _warm_entry_and_reference(dev, second, 136, (True, None))
    want_first = _snap(k, x[:first], res0[:first], w, scale, **_ready_outs(k, first, dev))
    one = pooled(dev, lambda: _ready_outs(k, first, dev))
    two = pooled(dev, lambda: _ready_outs(k, second, dev), side_stream(dev, one))
    early = park(one, lambda: k.compile(first))
    late = park(two, lambda: k.compile(second), cycles=4 * DELAY)
    got_first = _launch(k, x[:first], res0[:first], w, scale)
    assert not early.query() and not late.query(), "the first call did not overlap both pending initializations"
    early.synchronize()  # this row count's initialization and nothing else: the other stream stays parked
    _launch(k, x[:first], res0[:first], w, scale)  # the call that sees the first set's initialization complete
    got_second = _overlapping(k, (x, res0, w, scale), late)
    _assert_same(dict(zip(entry.OUTPUT_SLOTS, got_first)), want_first, f"rows {first}, initialized on the first stream")
    _assert_same(got_second, want_second, f"rows {second}, initialized on the second stream")


@pytest.mark.usefixtures("settled_records")
@pytest.mark.parametrize("out_reaches_the_call", ("by default", "passed back"))
@pytest.mark.parametrize("fill", ("the fill torch adds under deterministic algorithms", "a previous owner's fill of a recycled block"))
def test_entry_owned_out_waits_for_what_its_stream_still_owes_its_block(fill, out_reaches_the_call):
    """The entry-owned ``out`` is not initialized by the entry, but its block can still be written by the allocating stream:
    under ``torch.use_deterministic_algorithms`` torch fills a ``torch.empty`` itself, and a recycled block can carry the
    queued fill of its previous owner (a tensor filled and freed on the parked stream right before ``compile(rows)``).  A call
    on the original stream that writes the entry's ``out`` -- by default, or taken with ``outputs(rows)`` and passed back; its
    ``codes`` and ``scales`` are the caller's here -- is ordered behind that work too."""
    dev = _device_or_skip()
    rows = 7
    k, ops, want = _warm_entry_and_reference(dev, rows, 137, (True, None))
    warm_fills(dev, BF16, U8)
    recycled = []

    def allocate():
        if fill.startswith("a previous owner"):
            recycled.append(previous_owner(lambda: torch.empty(rows, HIDDEN, dtype=BF16, device=dev), 1.5))
            k.compile(rows)
        else:
            with deterministic_fill():
                k.compile(rows)

    pending = park(pooled(dev, lambda: _ready_outs(k, rows, dev)), allocate)
    out = k.outputs(rows)["out"]
    if recycled and out.data_ptr() != recycled[0]:
        pytest.skip("the allocator did not hand the freed block to the entry: the schedule shows nothing")
    mine = _ready_outs(k, rows, dev)
    passed = dict(out=out) if out_reaches_the_call == "passed back" else {}
    got = _overlapping(k, ops, pending, codes=mine["codes"], scales=mine["scales"], **passed)
    assert got["out"] is out and got["codes"] is mine["codes"]
    _assert_same(got, want, f"entry-owned out behind {fill}, {out_reaches_the_call}")


@pytest.mark.usefixtures("settled_records")
@pytest.mark.parametrize("how", ("the set", "its scales alone", "a view of its scales"))
def test_outputs_taken_by_the_caller_and_passed_back_wait_for_their_pending_initialization(how):
    """``outputs(rows)`` taken on a side stream behind a delay and PASSED BACK to a call on the original stream: the set whole;
    its ``scales`` beside caller-owned tensors; a VIEW of its ``scales`` (another tensor object over the same bytes).  The
    ordering follows the allocation, not the way a tensor reached the call."""
    dev = _device_or_skip()
    rows = 7
    k, ops, want = _warm_entry_and_reference(dev, rows, 138)
    taken = {}
    pending = park(pooled(dev, lambda: _ready_outs(k, rows, dev)), lambda: taken.update(k.outputs(rows)))
    mine = _ready_outs(k, rows, dev)
    passed = {
        "the set": dict(taken),
        "its scales alone": dict(mine, scales=taken["scales"]),
        "a view of its scales": dict(mine, scales=taken["scales"].view(U8)[:].view(E4M3)),
    }[how]
    assert (passed["scales"] is taken["scales"]) == (how != "a view of its scales")
    got = _overlapping(k, ops, pending, **passed)
    assert all(got[name] is passed[name] for name in passed), "a passed output is returned as given"
    _assert_same(got, want, f"{how}, passed back while the initialization was pending")


@pytest.mark.usefixtures("settled_records")
def test_slices_of_another_row_counts_set_wait_for_that_sets_pending_initialization():
    """The set of ANOTHER row count, taken on a parked side stream and passed to a call of fewer rows as slices that start
    INSIDE it (its rows from row 100 on, its second scale band): the launch is ordered behind the initialization of the set
    that holds the bytes it writes -- the call's own row count has no set and no record here -- and the scale band of the
    larger set that the call does not write is zero."""
    dev = _device_or_skip()
    rows, larger = 7, 200
    k, ops, want = _warm_entry_and_reference(dev, rows, 139, (True, None))
    taken = {}
    pending = park(pooled(dev, lambda: _ready_outs(k, larger, dev)), lambda: taken.update(k.outputs(larger)))
    got = _overlapping(k, ops, pending, out=taken["out"][100:], codes=taken["codes"][100:], scales=taken["scales"][128:])
    assert got["out"].data_ptr() == taken["out"][100].data_ptr() and got["scales"].data_ptr() == taken["scales"][128].data_ptr()
    _assert_same(dict(out=got["out"][:rows], codes=got["codes"][:rows], scales=got["scales"]), want, f"slices of the set of {larger} rows")
    assert bool((taken["scales"][:128].view(U8) == 0).all()), "the scale band the call does not write is not zero"


@pytest.mark.usefixtures("settled_records")
def test_two_streams_with_disjoint_entry_owned_outputs_each_wait_for_the_pending_initialization():
    """``compile(rows)`` on a parked side stream, then -- both while it is pending -- a call on stream A with the entry's
    ``out`` and ``codes`` and caller-owned scales and a call on stream B with caller-owned ``out`` and ``codes`` and the
    entry's SCALES.  The two launches share no output; each is ordered behind the initialization: the record of a pending
    initialization stays for the next stream."""
    dev = _device_or_skip()
    rows = 7
    k, ops_a, want_a = _warm_entry_and_reference(dev, rows, 140)
    ops_b = (make_operands(rows, HIDDEN, dev, seed=141)[0], *ops_a[1:])
    want_b = _snap(k, *ops_b, **_ready_outs(k, rows, dev))
    mine_a, mine_b = _ready_outs(k, rows, dev), _ready_outs(k, rows, dev)
    pending = park(pooled(dev, lambda: _ready_outs(k, rows, dev)), lambda: k.compile(rows))
    stream_a = side_stream(dev)
    with torch.cuda.stream(stream_a):
        got_a = dict(zip(entry.OUTPUT_SLOTS, _launch(k, *ops_a, scales=mine_a["scales"])))
    with torch.cuda.stream(side_stream(dev, stream_a)):
        got_b = _overlapping(k, ops_b, pending, out=mine_b["out"], codes=mine_b["codes"])
    owned = k.outputs(rows)
    assert got_a["out"] is owned["out"] and got_a["scales"] is mine_a["scales"] and got_b["scales"] is owned["scales"]
    _assert_same(got_a, want_a, "stream A: the entry's out and codes, caller-owned scales")
    _assert_same(got_b, want_b, "stream B: caller-owned out and codes, the entry's scales")


@pytest.mark.usefixtures("settled_records")
def test_documented_capture_flow_with_entry_owned_outputs_replays_bitwise_with_eager():
    """The documented flow of a capture with ENTRY-OWNED outputs: ``compile(rows)`` for every row count -- one on the current
    stream, one on a side stream behind a delay -- then ``with torch.cuda.graph(...)`` and the calls without outputs.  A set
    allocated before the context is entered is complete by then (the context synchronizes the device); the captured calls
    still read each set's event, with the capture check relaxed, and the capture stays valid."""
    dev = _device_or_skip()
    near, far = 6, 11
    k, (x, res0, w, scale), _ = _warm_entry_and_reference(dev, far, 142, (True, None))
    k.compile(near)
    parked = pooled(dev, lambda: _ready_outs(k, far, dev))
    park(parked, lambda: k.compile(far))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=side_stream(dev, parked)):
            got = {rows: dict(zip(entry.OUTPUT_SLOTS, _launch(k, x[:rows], res0[:rows], w, scale))) for rows in (near, far)}
        for label, seed in (("replay 1", None), ("replay 2, on new operand values", 143)):
            if seed is not None:
                x.copy_(make_operands(far, HIDDEN, dev, seed=seed)[0])
            for outs in got.values():
                outs["out"].view(I16).fill_(0x5A5A)
                outs["codes"].fill_(0x55)
                outs["scales"].view(U8).zero_()
            graph.replay()
            torch.cuda.synchronize()
            for rows, outs in got.items():
                want = _snap(k, x[:rows], res0[:rows], w, scale, **_ready_outs(k, rows, dev))
                _assert_same(outs, want, f"{label}: the entry-owned outputs of {rows} rows")
    finally:
        graph.reset()


@pytest.mark.usefixtures("settled_records")
def test_another_entry_that_writes_a_pending_set_waits_for_its_initialization():
    """The records are the DEVICE's, not an entry's: the set of entry A, taken on a parked side stream, is passed as the
    outputs of a call of entry B (warm, the same form).  B's launch writes A's pending set and is ordered behind it."""
    dev = _device_or_skip()
    rows = 7
    b, ops, want = _warm_entry_and_reference(dev, rows, 144)
    a = make_entry(dev, ORDER_FORM)
    taken = {}
    pending = park(pooled(dev, lambda: _ready_outs(a, rows, dev)), lambda: taken.update(a.outputs(rows)))
    got = _overlapping(b, ops, pending, **taken)
    _assert_same(got, want, "entry B wrote the set entry A allocated on another stream")


@pytest.mark.usefixtures("settled_records")
@pytest.mark.parametrize("state", ("complete and not read yet", "pending on a parked stream"))
def test_first_cuda_call_of_a_new_host_thread_is_ordered_behind_a_recorded_set(state):
    """A host thread whose FIRST CUDA call is the entry's warm launch -- no context is bound to it yet and its current stream
    is the default stream -- into the set ``compile(rows)`` allocated from the main thread: the launch is ordered like any other,
    behind a record no call has read yet and behind one still pending on a parked stream, and nothing is raised (the capture
    status of the default stream is not read: the driver answers for it only on a thread with a current context)."""
    dev = _device_or_skip()
    rows = 7
    k, ops, want = _warm_entry_and_reference(dev, rows, 146)
    pending = None
    if state.startswith("pending"):
        pending = park(pooled(dev, lambda: _ready_outs(k, rows, dev)), lambda: k.compile(rows))
    else:
        k.compile(rows)
        torch.cuda.synchronize()
    box = {}

    def first_call():
        try:
            box["got"] = _launch(k, *ops)
        except BaseException as err:  # noqa: BLE001  (reported by the assertion below)
            box["error"] = err

    thread = threading.Thread(target=first_call, daemon=True)
    thread.start()
    thread.join(120)
    assert not thread.is_alive() and "error" not in box, f"the first call of a new host thread: {box.get('error')!r}"
    assert pending is None or not pending.query(), "the call did not overlap the pending work (or it waited on the host)"
    torch.cuda.synchronize()
    got = {name: t for name, t in zip(entry.OUTPUT_SLOTS, box["got"]) if t is not None}
    _assert_same(got, want, f"the first call of a new host thread, the set {state}")


def _reused_handle_schedule():
    """The schedule of the case below; it destroys a stream the entry allocated on, so it runs through ``own_process``."""
    dev = _device_or_skip()
    rows = 7
    k, ops, want = _warm_entry_and_reference(dev, rows, 147)
    with recycled_handle(dev) as (first, successor):
        pending = park(pooled(dev, lambda: _ready_outs(k, rows, dev), first), lambda: k.compile(rows))
        with torch.cuda.stream(successor()):
            got = _overlapping(k, ops, pending)
    _assert_same(got, want, "entry-owned outputs initialized on a destroyed stream, written on the stream that got its handle")


def test_new_stream_given_the_raw_handle_of_a_destroyed_allocating_stream_waits_for_the_pending_initialization():
    """A raw handle does not name a stream for good.  ``compile(rows)`` on a stream of the caller's own behind a delay; that
    stream is destroyed while the work is queued (the work still runs) and the caller's NEXT stream gets its handle from the
    driver: the call on that one is ordered behind the set's zero-fill like a call on any other stream.  In a process of its
    own: torch keeps the entry's buffers under the destroyed stream's handle."""
    _device_or_skip()
    own_process(_reused_handle_schedule)


DESTROYED_STREAM_PATHS = ("the next stream gets the handle", "the next stream gets another handle", "an assertion fails behind the destroy")


def _stream_handles(dev):
    """The raw stream handles torch's allocator names on ``dev``: every segment it holds is kept under the handle of the
    stream that allocated it, and that handle is synchronized when the segment's memory goes back to the driver."""
    return {segment["stream"] for segment in torch.cuda.memory_snapshot() if segment["device"] == dev.index}


def _destroyed_stream_schedule(path):
    """What the schedule above does to torch, without an entry: an allocation with its fill queued behind a delay on a stream
    made with the driver, that stream destroyed while the work is pending, and the next stream.  ``path``: the next stream
    gets the handle; it gets ANOTHER one (forced: a stream made between the destroy and the next create takes the handle)
    and ``recycled_handle`` skips, the allocation still alive under the destroyed stream's handle; an assertion fails
    behind the destroy.  The next stream's fill overlaps the destroyed stream's pending work: the late zero-fill lands on
    top of it.  Where the block ends normally the handle still has a stream, so torch can return what it holds under it."""
    dev = torch.device("cuda", torch.cuda.current_device())
    drv = pytest.importorskip("cuda.bindings.driver")
    warm_fills(dev, U8)
    held = []
    with recycled_handle(dev) as (first, successor):
        handle = first.cuda_stream
        pending = park(first, lambda: held.append(torch.zeros(7, HIDDEN, dtype=U8, device=dev)))
        assert handle in _stream_handles(dev), "torch does not keep the allocation under the raw handle of the stream it was made on"
        if path == DESTROYED_STREAM_PATHS[1]:
            destroy = drv.cuStreamDestroy

            def destroy_and_take_the_handle(stream):
                result = destroy(stream)
                with torch.cuda.device(dev):
                    held.append(drv.cuStreamCreate(drv.CUstream_flags.CU_STREAM_NON_BLOCKING))
                return result

            drv.cuStreamDestroy = destroy_and_take_the_handle  # for the rest of this process: it ends with the schedule
        stream = successor()
        if path == DESTROYED_STREAM_PATHS[1]:
            pytest.skip("the driver gave the next stream the destroyed stream's handle although a stream was made in between")
        assert stream.cuda_stream == handle and not pending.query(), "the next stream has the handle while the destroyed stream's work is pending"
        with torch.cuda.stream(stream):
            held[0].fill_(1)
        assert path != DESTROYED_STREAM_PATHS[2], "the schedule's own failure, behind the destroy"
    torch.cuda.synchronize(dev)
    assert bool((held[0] == 0).all()), "the next stream's fill did not overlap the destroyed stream's pending zero-fill"
    held.clear()
    torch.cuda.empty_cache()
    assert handle not in _stream_handles(dev), "torch did not return the memory it held under the handle"


@pytest.mark.parametrize("path", DESTROYED_STREAM_PATHS)
def test_schedule_that_destroys_a_stream_leaves_the_suites_process_nothing_under_the_streams_handle(path, monkeypatch):
    """What ``own_process`` and ``recycled_handle`` hold, on any CUDA device (whatever its compute capability; the driver
    binding and torch's delay kernel are needed, no kernel of an entry is launched).  A schedule that destroys a stream
    torch allocated under runs in a process of its own on each of its paths -- it passes, ``recycled_handle`` skips it
    because the next stream got another handle, an assertion fails in it -- and its outcome comes back as the case's.
    Behind each, THIS process names no stream handle it did not name before, synchronizes and empties its cache; and
    ``recycled_handle`` is refused here before a stream is made."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    drv = pytest.importorskip("cuda.bindings.driver")
    if not hasattr(torch.cuda, "_sleep"):
        pytest.skip("torch.cuda._sleep is unavailable")
    dev = torch.device("cuda", torch.cuda.current_device())
    mine = torch.zeros(16, dtype=U8, device=dev)  # this process holds device memory under a stream of its own
    named = _stream_handles(dev)
    if path == DESTROYED_STREAM_PATHS[0]:
        own_process(_destroyed_stream_schedule, path)
    elif path == DESTROYED_STREAM_PATHS[1]:
        with pytest.raises(pytest.skip.Exception) as skipped:
            own_process(_destroyed_stream_schedule, path)
        if "another raw handle" not in str(skipped.value):
            pytest.skip(str(skipped.value))  # the path cannot be forced with this driver
    else:
        with pytest.raises(pytest.fail.Exception, match="the schedule's own failure, behind the destroy"):
            own_process(_destroyed_stream_schedule, path)

    def no_stream(*args, **kwargs):
        raise AssertionError("a stream was made for recycled_handle in the suite's process")

    monkeypatch.setattr(drv, "cuStreamCreate", no_stream)
    with pytest.raises(RuntimeError, match="in a process of its own"):
        with recycled_handle(dev):
            pass
    monkeypatch.undo()
    assert _stream_handles(dev) <= named, "the suite's process holds memory under a stream handle it did not hold before"
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    assert bool((mine == 0).all())


@pytest.mark.usefixtures("settled_records")
@pytest.mark.parametrize("capture", ("no capture", "a capture open on another stream", "captured on that stream"))
def test_call_on_the_allocating_stream_itself_is_ordered_behind_its_own_pending_initialization(capture):
    """``compile(rows)`` on a side stream behind a delay and the call ON THAT STREAM while the work is queued.  Eager, the
    stream waits for the event it recorded itself: the event is behind the launch in stream order already, so the wait holds
    up neither the stream nor the host -- also while another stream of the thread is capturing (the wait is enqueued with the
    capture check relaxed, and that capture stays valid).  Captured on that stream, the launch cannot wait for an event
    recorded outside the capture: the host waits for that ONE event, as it does for any other allocating stream."""
    dev = _device_or_skip()
    rows = 6
    k, ops, want = _warm_entry_and_reference(dev, rows, 148, (True, None))
    side = pooled(dev, lambda: _ready_outs(k, rows, dev))
    capturing = {"no capture": None, "a capture open on another stream": side_stream(dev, side), "captured on that stream": side}[capture]
    probe = torch.zeros(16, dtype=U8, device=dev)
    graph = torch.cuda.CUDAGraph()
    pending = park(side, lambda: k.compile(rows))
    try:
        with raw_capture(graph, capturing):
            if capturing is not None:
                with torch.cuda.stream(capturing):
                    probe.fill_(7)
            with torch.cuda.stream(side):
                got = dict(zip(entry.OUTPUT_SLOTS, _launch(k, *ops)))
            with relaxed_capture_check():  # a capture may be open: an event is read with this thread's check relaxed
                kept, overlapped = len(init_order.pending_of(dev)), not pending.query()
        complete = pending.query()
        if capturing is not None:
            graph.replay()
        torch.cuda.synchronize()
        if capturing is side:  # the host wait drops the record; the initialization is complete when the capture ends
            assert kept == 0 and complete, "the captured call did not wait on the host for the pending initialization"
        else:  # the stream wait keeps the record for the next stream, and the host does not wait
            assert kept == 1 and overlapped, f"the eager call kept {kept} record(s) and {'did not wait' if overlapped else 'WAITED'} on the host"
        _assert_same(got, want, f"the call on the allocating stream itself, {capture}")
        assert capturing is None or bool((probe == 7).all()), "the capture did not replay"
    finally:
        graph.reset()


@pytest.mark.usefixtures("settled_records")
def test_residual_laid_over_a_pending_set_waits_for_its_initialization():
    """An operand the launch writes IN PLACE counts like an output: under ``store_residual`` the launch stores ``x`` into
    ``residual``, here rows of the entry-owned ``out`` of ANOTHER row count, allocated on a parked side stream under
    deterministic algorithms (torch's fill of that set is queued).  The stored residual is ``x``'s bytes."""
    dev = _device_or_skip()
    rows, form = 7, "store-bf16"
    k, (x, res0, w, scale), want = _warm_entry_and_reference(dev, rows, 145, form=form)
    warm_fills(dev, BF16)
    taken = {}

    def allocate():
        with deterministic_fill():
            taken.update(k.outputs(2 * rows))

    pending = park(pooled(dev, lambda: _ready_outs(k, 2 * rows, dev)), allocate)
    residual = taken["out"][rows:]
    out, _, _ = k(x, residual, w, None, out=_ready_outs(k, rows, dev)["out"])
    assert not pending.query(), "the call did not overlap the pending work (or it waited on the host)"
    torch.cuda.synchronize()
    _assert_same(dict(residual=residual, out=out), want, "the residual stored into a pending set")


def test_warm_entry_rejects_a_bad_binding_before_the_compiled_kernel_is_looked_up():
    dev = _device_or_skip()
    k = make_entry(dev, "add-bf16-e4m3")
    x, res0, w = make_operands(2, HIDDEN, dev)
    scale = scale_tensor(0.02, dev)
    want = _snap(k, x, res0, w, scale)
    residual = res0.clone()
    with pytest.raises(TypeError, match="x must be torch.bfloat16"):
        k(x.float(), residual, w, scale)
    with pytest.raises(ValueError, match="every operand must live on one device"):
        k(x.cpu(), residual, w, scale)
    with pytest.raises(ValueError, match=r"x must be \[rows, 5120\]"):
        k(x[:, :2048].contiguous(), residual, w, scale)
    with pytest.raises(ValueError, match="residual is required by this form"):
        k(x, None, w, scale)
    with pytest.raises(ValueError, match="scale must be one fp32 element"):
        k(x, residual, w, torch.tensor([0.01, 0.02], device=dev))
    with pytest.raises(ValueError, match="residual must not overlap x"):
        k(x, x, w, scale)
    with pytest.raises(ValueError, match="scales was given but the form does not write it"):
        k(x, residual, w, scale, scales=torch.zeros(128, 320, dtype=E4M3, device=dev))
    z = torch.ones(1, device=dev, dtype=torch.complex64)  # its ``.conj().imag``: a contiguous fp32 view with the lazy negative bit
    with pytest.raises(NotImplementedError, match="needs scale without the lazy negative bit"):
        k(x, residual, w, z.conj().imag)
    with pytest.raises(NotImplementedError, match="needs x without the lazy negative bit"):
        k(torch._neg_view(x), residual, w, scale)
    torch.cuda.synchronize()
    assert _same(residual, res0), "a declined warm call launches nothing: the residual is untouched"
    owned = k.outputs(2)
    assert _same(owned["out"], want["out"]) and _same(owned["codes"], want["codes"])


def test_returned_output_as_the_residual_is_declined_before_the_launch():
    """A tensor an earlier call returned comes back as the residual while ``out`` is not passed: the launch would update the residual
    in place and write the normalized value into the SAME tensor (the entry-owned ``out`` of the row count).  With ``x = 1``, a zero
    weight and the returned tensor filled with 2, the call is declined by name before the launch -- the tensor still holds 2, neither
    the residual's 3 nor the normalized value.  With a caller-owned ``out`` the same residual is served: it holds ``x + residual =
    3`` and ``out`` holds the bytes of a call on separate tensors."""
    dev = _device_or_skip()
    k = make_entry(dev, "add-bf16")
    x = torch.ones(1, HIDDEN, dtype=BF16, device=dev)
    weight = torch.zeros(HIDDEN, dtype=BF16, device=dev)
    returned, _, _ = k(x, torch.ones_like(x), weight, None)
    torch.cuda.synchronize()
    assert returned is k.outputs(1)["out"]
    returned.fill_(2)
    with pytest.raises(ValueError, match="the entry-owned out must not overlap residual .*pass a caller-owned out"):
        k(x, returned, weight, None)
    torch.cuda.synchronize()
    assert bool((returned == 2).all()), "a declined call launches nothing: the returned tensor holds its bytes"
    want = torch.full_like(x, float("nan"))
    separate = torch.full_like(x, 2)
    k(x, separate, weight, None, out=want)
    mine = torch.full_like(x, float("nan"))
    out, _, _ = k(x, returned, weight, None, out=mine)
    torch.cuda.synchronize()
    assert out is mine and _same(mine, want), "with a caller-owned out the call writes the bytes of a call on separate tensors"
    assert bool((returned == 3).all()) and _same(returned, separate), "the residual holds x + residual"
    assert bool(torch.isfinite(want.float()).all()), "the comparison is on written values, not on the sentinel"


def test_entry_on_another_device_launches_there_and_keeps_the_callers_device_current():
    """Rule 5 (the device is implicit state exactly like the stream): an entry built for a device that is NOT the caller's current one
    compiles and launches there, returns that device's bytes, and leaves the caller's current device as it was."""
    _device_or_skip()
    if torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices are required")
    other = torch.device("cuda", (torch.cuda.current_device() + 1) % torch.cuda.device_count())
    cc = torch.cuda.get_device_capability(other)
    if not entry.cc_supported(cc) or entry._dsl_error(cc) is not None:
        pytest.skip(f"the second device (cc {cc[0]}.{cc[1]}) is not served")
    current = torch.cuda.current_device()
    form = "add-bf16-e4m3"
    k = make_entry(other, form)
    x, res0, w = make_operands(3, HIDDEN, other, seed=91)
    scale = scale_tensor(0.02, other)
    residual = res0.clone()
    out, codes, _ = k(x, residual, w, scale)
    torch.cuda.synchronize(other)
    assert torch.cuda.current_device() == current and out.device == other and codes.device == other
    with torch.cuda.device(other):  # the references are plain torch math: run them with the operands' device current
        assert_reference(form, dict(residual=residual, out=out, codes=codes), x, res0, w, scale, label="an entry on a non-current device")


@pytest.mark.parametrize("arm, arm_id", list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS)), ids=LAUNCH_ARM_IDS)
@pytest.mark.parametrize("form, rows", (("add-bf16-e4m3", 1), ("add-nvfp4", 3), ("none-bf16", 17), ("store-bf16-nvfp4", 160), ("add-e4m3_row", 3)))
def test_launch_facts_equal_the_profilers_record_of_a_launch(form, rows, arm, arm_id):
    """One call is ONE kernel launch whose profiler record equals the entry's launch facts: the kernel's name is the entry's symbol of
    the compiled form -- which carries the form's text directly behind the kernel's name -- and grid, block and shared memory are the
    launch shape.  Before the first compile the entry names no symbol."""
    dev = _device_or_skip()
    k = make_entry(dev, form, arm)
    assert k.kernel_symbols_for(rows) == (), "nothing is compiled yet"
    x, res0, w = make_operands(rows, HIDDEN, dev, seed=95)
    scale = scale_tensor(1.0, dev) if k.cfg.TAKES_SCALE else None
    residual = res0.clone()
    record = assert_facts_equal_the_launch(k, lambda: _launch(k, x, residual, w, scale), rows)
    head = SYMBOL + str(k.cfg)
    assert record.name.startswith(head + "_") and len(head) <= 100, record.name
    assert k.kernel_symbols_for(rows) == (record.name,) == k.kernel_symbols_for(kcfg.MAX_ROWS), "one compiled kernel answers every row count"
    assert k.form_for(rows) == asdict(k.cfg)
