# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The FP4 row quantization decode step (``cudnn.row_quantize.frost.row_quantize_fp4_decode``): on the host the config's limits and
tables, the three launch arms, every typed decline of the entry (CPU tensors), the DSL gates (version, target, compiler), the
plan-time-only compile key, the launch facts, the lazy export, why the reference's global scales are what they are, the accept /
reject pair of width 17408 per compute capability, the gate / up exact case the device cell launches, and the kernel's
RENDERING for the claimed targets (the instructions that define the rounding chain, the position of the dependent-launch wait, the
byte every global load and store addresses, one text for every claimed target, the operand wiring of the compiled kernel, the
form inside the first 100 characters of the symbol) and the scale positions against the layout a block-scaled FP4 multiply
reads; on a cc 10.x device the bytes
against the independent references of ``row_quantize_fp4_decode_utils`` (the block scales bitwise, the two-code bracket), the scale
byte of EVERY finite bf16 block maximum under eleven global scales, the exact cells (codes bitwise), the equality with the NVFP4 form
of the add + RMSNorm + quantize step, at width 17408 (two thread blocks a row) the reference at 1 .. 8192 rows, the seam between a
row's two thread blocks, the equality with the gate / up entry on exact rounding ties and the decline on a part the width is not
listed for, blocks with a NaN or an infinity, output ownership per output, the bit-neutral arms, the wait
behind a predecessor that released early, the release beside a dependent launch, CUDA-graph replay, the warm path's allocation /
synchronization discipline, the ordering of a launch behind the pending initialization of every entry-owned pair it writes, however
the tensor reached the call (by default, passed back whole or as a view, the pair of another row count; eager, in a raw capture and in
the documented capture flow, per row count, from two streams, on a recycled block; on the host its decision tables and the place of
the record behind the fill) and the profiler's record of a launch.

THE GATE / UP SOURCE (``source="swiglu"``: ``x`` holds a row's gate and up halves, the kernel quantizes ``bf16(silu(gate) x up)``)
has the last section of this module: on the host the argument's accept / reject pairs (its values, its width, the shape of ``x``,
the overlap rule over BOTH halves of ``x``, its own list of compute capabilities), the references' own checks (the one rounding,
the bracket against a model of the kernel's chain and against three other chains) and the rendering (the four loads and their
addresses, the SiLU chain and the one rounding per element, which register reaches which operand); on a listed device the bytes
against the reference, the exact cases (codes equal to the default source's on the same values), blocks whose value is not
finite, the launch arms, the profiler's record, and the decline on a part outside the source's list.

No cell arms a timer of its own: every device cell synchronizes under the suite's per-test watchdog (``CUDNN_TEST_TIMEOUT`` in
``test/python/conftest.py``).  The kernel has no barrier and no shared memory, so a trip of that watchdog on a launch is a hang of the
dependent-launch pair or of the caller's chain -- audit those; never a larger limit."""

import json
import os
import re
import subprocess
import sys
import textwrap
from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from row_quantize_fp4_decode_utils import (  # noqa: E402  (the launch arms, the global scales, the operand builders, the references, the device gate)
    BF16,
    BF16_FINITE,
    BLOCK,
    BLOCKS,
    CONSTRUCTED_SCALE_BITS,
    E4M3,
    EXACT_ROWS,
    FP4_MAX_RCP_BITS,
    GATE_UP_HIDDEN,
    GATE_UP_SCALE_BITS,
    LAUNCH_ARM_IDS,
    LAUNCH_ARMS,
    LAUNCH_OF_WIDTH,
    ODD_SCALE_BITS,
    PLAIN_SCALE_BITS,
    POWER_OF_TWO_SCALE_BITS,
    SCALE_BITS,
    SILU_IDENTITY_FROM,
    SWIGLU,
    SWIGLU_EXACT_ROWS,
    SWIGLU_HALF,
    SWIGLU_WIDTH,
    U8,
    WIDE_WIDTH,
    WIDTH,
    WIDTHS,
    _device_or_skip,
    all_maxima_operand,
    assert_codes,
    assert_reference,
    assert_swiglu_reference,
    atoms_of,
    bf16_from_patterns,
    bf16_round_once,
    code_domain_operand,
    exact_blocks,
    exact_codes,
    exact_operands,
    gate_up_tie_case,
    interleave_gate_up,
    make_entry,
    make_gate_up,
    make_operands,
    make_swiglu_x,
    maxima_scale_bytes,
    ptx_global_accesses,
    sass_wiring_facts,
    scale_byte_index,
    scale_bytes,
    scale_bytes_of_rows,
    scale_id,
    scale_layout_mask,
    scale_rows,
    scale_tensor,
    silu_identity,
    swiglu_exact_case,
    swiglu_value_bracket,
    unpack_e2m1,
)

from cudnn.frost import init_order  # noqa: E402
from cudnn.row_quantize.frost import row_quantize_fp4_decode as entry  # noqa: E402
from cudnn.row_quantize.frost.kernel import row_quantize_fp4_decode_config as kcfg  # noqa: E402
from init_order_schedules import host_allocations, park, pooled, settled_records, spans_of, stand_ins  # noqa: E402, F401  (settled_records is a fixture)
from launch_records import assert_facts_equal_the_launch  # noqa: E402

pytestmark = [pytest.mark.L0]

ROWS = (1, 2, 3, 6, 8, 64, 129, 1024)
#: the largest row count of the cells that run every scale, launch arm and replay; also the rows of a slab the reference runs on
WAVE_ROWS = 1024
SYMBOL = "cudnn_kernel_cutlass_frost_row_quantize_fp4_"
THREADS = WIDTH // BLOCK
WIDE_BLOCKS = WIDE_WIDTH // BLOCK
#: the row counts of the wide-width reference cells: one row, the two sides of 64, one whole scale band, the row ceiling
WIDE_ROWS = (1, 64, 65, 128, 8192)
#: rows of a slab the wide-width reference runs on (whole scale bands)
WIDE_SLAB_ROWS = 512
QUARTER_SCALE_BITS = 0x3E800000  # 0.25: a power-of-two global scale (exact blocks are pinned bitwise under it)


def wid(width):
    return f"w{width}"


def _cfg(arm=(None, None), width=WIDTH, source=None):
    if source is None:
        return entry.make_cfg(width, pdl=arm[0], pdl_release=arm[1])
    return entry.make_cfg(width, pdl=arm[0], pdl_release=arm[1], source=source)


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the config
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.cpu_only_test
def test_config_constants_and_tables():
    """The limits, the derived launch quantities, the layout arithmetic and the two EMPTY tables (no shared-memory buffer, no
    synchronization object).  ``MAX_ROWS x MAX_WIDTH`` stays inside the signed 32-bit element index: an invariant of the constants,
    which is why no call declines on it."""
    limits = (kcfg.BLOCK, kcfg.WARP, kcfg.WIDTH_STEP, kcfg.MAX_THREADS, kcfg.MAX_ROW_CTAS, kcfg.ONE_CTA_MAX_WIDTH, kcfg.MAX_WIDTH, kcfg.MAX_ROWS)
    assert limits == (16, 32, 512, 1024, 2, 16384, 32768, 8192)
    assert kcfg.SERVED_WIDTH == WIDTHS == (5120, 17408) and all(kcfg.validate_width(w) == w for w in kcfg.SERVED_WIDTH)
    assert kcfg.MAX_ROWS * kcfg.MAX_WIDTH == 268_435_456 <= kcfg.ROW_ADDRESS_LIMIT == 2**31 - 1
    assert (kcfg.SF_TILE_ROWS, kcfg.SF_ATOM_COLS, kcfg.SF_ATOM_BYTES, kcfg.SM_THREADS) == (128, 4, 512, 2048)
    cfg, wide = _cfg(), _cfg(width=WIDE_WIDTH)
    assert (cfg.ROW_CTAS, cfg.THREADS, cfg.WARPS, cfg.SMEM_BYTES, cfg.SF_BLOCKS, cfg.SF_ATOMS, cfg.CTAS_PER_SM) == (1, 320, 10, 0, 320, 80, 6)
    assert (wide.ROW_CTAS, wide.THREADS, wide.WARPS, wide.SMEM_BYTES, wide.SF_BLOCKS, wide.SF_ATOMS, wide.CTAS_PER_SM) == (2, 544, 17, 0, 1088, 272, 3)
    assert all((form.ROW_CTAS, form.THREADS) == LAUNCH_OF_WIDTH[form.WIDTH] for form in (cfg, wide))
    assert cfg.THREADS % kcfg.WARP == 0 and cfg.SF_BLOCKS % kcfg.SF_ATOM_COLS == 0, "full warps; whole scale atoms (no padded scale column)"
    one = range(kcfg.WIDTH_STEP, kcfg.ONE_CTA_MAX_WIDTH + 1, kcfg.WIDTH_STEP)
    two = range(kcfg.ONE_CTA_MAX_WIDTH + 2 * kcfg.WIDTH_STEP, kcfg.MAX_WIDTH + 1, 2 * kcfg.WIDTH_STEP)
    for width in (*one, *two):  # every structural width: full warps and whole scale atoms per thread block, every block owned once
        form = kcfg.Cfg(WIDTH=kcfg.validate_width(width), PDL=False, PDL_RELEASE=False)
        assert form.ROW_CTAS == (1 if width in one else 2) and form.ROW_CTAS * form.THREADS * kcfg.BLOCK == width, width
        assert (
            0 < form.THREADS <= 1024 and form.THREADS % kcfg.WARP == 0 and form.THREADS % kcfg.SF_ATOM_COLS == 0 and form.SF_ATOMS * 4 == form.SF_BLOCKS
        ), width
        assert form.SMEM_BYTES == 0 and form.CTAS_PER_SM == 2048 // form.THREADS >= 2, width
    for form in (cfg, wide):
        assert kcfg.smem_table(form) == () and kcfg.barrier_ledger(form) == {}
        assert sum(kcfg.barrier_ledger(form).values()) == 0, "SUM(issuing lanes) == the count of every barrier: there is none"
    assert [kcfg.scale_rows(r) for r in (1, 127, 128, 129, 256, 257, 1024, 8191, 8192)] == [128, 128, 128, 256, 256, 384, 1024, 8192, 8192]
    assert entry.scale_rows is kcfg.scale_rows and all(scale_rows(r) == kcfg.scale_rows(r) for r in range(1, kcfg.MAX_ROWS + 1))
    index = scale_byte_index(300)  # the layout written out in the test helpers, not through the package
    for row in (0, 1, 31, 32, 63, 64, 95, 96, 127, 128, 129, 255, 256, 299):
        assert [kcfg.scale_byte_offset(cfg, row, block) for block in range(BLOCKS)] == index[row].tolist(), row
    whole = sorted(kcfg.scale_byte_offset(cfg, row, block) for row in range(256) for block in range(BLOCKS))
    assert whole == list(range(256 * BLOCKS)), "two whole bands: the layout is a bijection onto the scale buffer's bytes"
    index = scale_byte_index(130, WIDE_WIDTH)
    for row in (0, 31, 32, 127, 128, 129):
        assert [kcfg.scale_byte_offset(wide, row, block) for block in range(WIDE_BLOCKS)] == index[row].tolist(), row
    assert sorted(scale_byte_index(256, WIDE_WIDTH).reshape(-1).tolist()) == list(range(256 * WIDE_BLOCKS)), "the wide width: a bijection as well"


@pytest.mark.cpu_only_test
def test_form_text_is_compact_unique_and_inside_the_first_100_characters_of_the_symbol():
    texts = {str(_cfg(arm)) for arm in LAUNCH_ARMS}
    assert len(texts) == len(LAUNCH_ARMS)
    assert _cfg((True, True)) == _cfg((True, None))
    assert all(len(SYMBOL + text) <= 100 and re.fullmatch(r"[a-z0-9_]+", text) for text in texts)
    assert _cfg((True, False)).LAUNCH_ARM == "wait" and _cfg().LAUNCH_ARM == "plain"


@pytest.mark.cpu_only_test
def test_cfg_knobs_validate_by_name():
    """Construction declines, by type and by name, without torch: the width's structure, the served set, the launch knobs."""
    for width in ("5120", 5120.0, None, True):
        with pytest.raises(TypeError, match="width must be an int"):
            entry.make_cfg(width)
    structure = (
        r"width must be a multiple of 512 in 512 \.\. 16384 \(one thread block a row\) or a multiple of 1024 above 16384 up to 32768 "
        r"\(two thread blocks a row\); .* at most 1024 threads in a thread block; got "
    )
    # not a multiple of 512; above 16384 and not a multiple of 1024 (16896, 17920); above the structure (33792)
    for width in (0, -512, 511, 5121, 5136, 256, 16384 + 512, 17920, 32768 + 1024):
        with pytest.raises(ValueError, match=structure + f"{width}$"):
            entry.make_cfg(width)
    for width in (512, 2048, 4096, 5632, 16384, 18432, 32768):  # structurally valid, not served
        with pytest.raises(NotImplementedError, match=rf"serves width 5120, 17408 \(validated\); got width {width}$"):
            entry.make_cfg(width)
    assert entry.make_cfg(WIDE_WIDTH) == kcfg.Cfg(WIDE_WIDTH, False, False) and entry.make_cfg(WIDE_WIDTH, pdl=True) == kcfg.Cfg(WIDE_WIDTH, True, True)
    for knob in ("pdl", "pdl_release"):
        for bad in (1, 0, "yes", 1.0):
            with pytest.raises(TypeError, match=f"{knob} must be a bool or None"):
                entry.make_cfg(WIDTH, **{knob: bad})
    for pdl in (None, False):
        with pytest.raises(ValueError, match="pdl_release releases dependents after this launch's own wait and needs pdl=True"):
            entry.make_cfg(WIDTH, pdl=pdl, pdl_release=True)
    assert entry.make_cfg(WIDTH, pdl=False, pdl_release=False) == entry.make_cfg(WIDTH) == kcfg.Cfg(WIDTH, False, False)
    assert entry.make_cfg(WIDTH, pdl=True, pdl_release=False) == kcfg.Cfg(WIDTH, True, False)
    with pytest.raises(TypeError, match="cfg must be a row_quantize_fp4_decode_config.Cfg"):
        kcfg.validate_cfg(dict(WIDTH=WIDTH))
    for field in ("PDL", "PDL_RELEASE"):
        with pytest.raises(TypeError, match=f"{field.lower()} must be a bool"):
            kcfg.validate_cfg(replace(kcfg.Cfg(WIDTH, True, True), **{field: 1}))
    with pytest.raises(ValueError, match="needs pdl=True"):
        kcfg.validate_cfg(kcfg.Cfg(WIDTH, False, True))
    for rows in (1.0, "1", None, True):
        with pytest.raises(TypeError, match="rows must be an int"):
            kcfg.validate_rows(rows)
    with pytest.raises(ValueError, match="rows must be at least 1, got 0"):
        kcfg.validate_rows(0)
    with pytest.raises(NotImplementedError, match="serves at most 8192 rows per call; got 8193"):
        kcfg.validate_rows(8193)
    assert kcfg.validate_rows(1) == 1 and kcfg.validate_rows(8191) == 8191 and kcfg.validate_rows(8192) == 8192


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the typed declines of a call (CPU tensors; nothing is compiled or launched)
# ---------------------------------------------------------------------------------------------------------------------------
def _host_operands(rows=3, own=True, extra_rows=0, width=WIDTH):
    """Served CPU operands of ``rows`` rows: ``x``, ``scale`` and (``own``) caller-owned ``codes`` and ``scales``."""
    ops = dict(x=torch.zeros(rows, width, dtype=BF16), scale=torch.ones(1, dtype=torch.float32))
    if own:
        ops["codes"] = torch.zeros(rows + extra_rows, width // 2, dtype=U8)
        ops["scales"] = torch.zeros(scale_rows(rows) + (128 if extra_rows else 0), width // BLOCK, dtype=E4M3)
    return ops


def _check(ops, width=WIDTH, **kw):
    return entry.check_support(_cfg(width=width), ops["x"], ops["scale"], ops.get("codes"), ops.get("scales"), **kw)


@pytest.mark.cpu_only_test
def test_served_operands_pass_the_host_checks():
    for rows in (1, 3, 128, 129, 1024, 8191, 8192):
        for own in (True, False):
            for extra in (0, 5):
                assert _check(_host_operands(rows, own, extra), device_cc=(10, 0)) == rows
    ops = _host_operands()
    assert _check(dict(ops, scale=torch.ones((), dtype=torch.float32)), device_cc=(10, 3)) == 3, "a 0-d scale"
    assert entry.check_binding(_cfg((True, None)), ops["x"], ops["scale"]) == 3
    for rows in (1, 129):  # the wide width: the same checks on its own shapes
        for own in (True, False):
            assert _check(_host_operands(rows, own, width=WIDE_WIDTH), WIDE_WIDTH, device_cc=(10, 0)) == rows
    with pytest.raises(ValueError, match=r"x must be \[rows, 17408\] with at least one row; got \(3, 5120\)"):
        _check(_host_operands(), WIDE_WIDTH, device_cc=(10, 0))
    with pytest.raises(ValueError, match=r"scales must be \[>= 128, 1088\]; got \(128, 320\)"):
        _check(dict(_host_operands(width=WIDE_WIDTH), scales=torch.zeros(128, BLOCKS, dtype=E4M3)), WIDE_WIDTH, device_cc=(10, 0))


def _misaligned(dtype, shape, elements=1):
    """A contiguous CPU tensor of ``shape`` whose first byte sits ``elements`` ELEMENTS past a 16-byte aligned address."""
    n = 1
    for d in shape:
        n *= d
    backing = U8 if dtype == E4M3 else dtype
    t = torch.zeros(n + 64, dtype=backing)
    start = ((-t.data_ptr()) % 16) // t.element_size() + elements
    t = t[start : start + n].view(dtype).view(*shape)
    assert t.data_ptr() % 16 == elements * t.element_size() and t.is_contiguous()
    return t


def _misaligned_scale():
    """One fp32 element at an address that is not a multiple of 4 (a byte buffer read at an odd offset)."""
    buf = bytearray(64)
    base = torch.frombuffer(buf, dtype=U8).data_ptr()
    return torch.frombuffer(buf, dtype=torch.float32, count=1, offset=1 + (-base) % 4)  # address % 4 == 1


def _overlapping():
    """``(x, codes)`` on ONE byte buffer: ``codes`` starts inside the bytes of ``x``."""
    rows = 3
    raw = torch.zeros(rows * WIDTH * 2 + rows * (WIDTH // 2), dtype=U8)
    x = raw[: rows * WIDTH * 2].view(BF16).reshape(rows, WIDTH)
    codes = raw[1024 : 1024 + rows * (WIDTH // 2)].reshape(rows, WIDTH // 2)
    return x, codes


def _mutations():
    """``{name: (operands, exception type, message pattern)}``: ONE change per decline of a call."""
    base = _host_operands()
    wide = torch.zeros(3, 2 * WIDTH, dtype=BF16)
    over_x, over_codes = _overlapping()
    raw = torch.zeros(128 * BLOCKS + 3 * (WIDTH // 2), dtype=U8)  # ONE byte buffer under a scale band and, from byte 160 on, three code rows
    band = raw[: 128 * BLOCKS].view(E4M3).reshape(128, BLOCKS)
    cases = {
        "x-missing": (dict(base, x=None), TypeError, "x must be a torch.Tensor, got NoneType"),
        "scale-missing": (dict(base, scale=None), TypeError, "scale must be a torch.Tensor, got NoneType"),
        "x-not-a-tensor": (dict(base, x=[[0.0] * WIDTH]), TypeError, "x must be a torch.Tensor, got list"),
        "scale-not-a-tensor": (dict(base, scale=1.0), TypeError, "scale must be a torch.Tensor, got float"),
        "codes-not-a-tensor": (dict(base, codes=bytearray(8)), TypeError, "codes must be a torch.Tensor, got bytearray"),
        "x-fp32": (dict(base, x=base["x"].float()), TypeError, r"x must be torch.bfloat16 \(kernel-native; callers convert\), got torch.float32"),
        "x-fp16": (dict(base, x=base["x"].half()), TypeError, "x must be torch.bfloat16"),
        "scale-fp64": (dict(base, scale=base["scale"].double()), TypeError, "scale must be torch.float32"),
        "scale-bf16": (dict(base, scale=base["scale"].bfloat16()), TypeError, "scale must be torch.float32"),
        "codes-int8": (dict(base, codes=base["codes"].view(torch.int8)), TypeError, "codes must be torch.uint8"),
        "codes-e4m3": (dict(base, codes=base["codes"].view(E4M3)), TypeError, "codes must be torch.uint8"),
        "scales-uint8": (dict(base, scales=base["scales"].view(U8)), TypeError, "scales must be torch.float8_e4m3fn"),
        "scales-e5m2": (dict(base, scales=base["scales"].view(torch.float8_e5m2)), TypeError, "scales must be torch.float8_e4m3fn"),
        "x-1d": (dict(base, x=base["x"].reshape(-1)), ValueError, r"x must be \[rows, 5120\] with at least one row"),
        "x-3d": (dict(base, x=base["x"].reshape(1, 3, WIDTH)), ValueError, r"x must be \[rows, 5120\]"),
        "x-other-width": (dict(base, x=torch.zeros(3, 4096, dtype=BF16)), ValueError, r"x must be \[rows, 5120\].*got \(3, 4096\)"),
        "zero-rows": (dict(base, x=base["x"][:0]), ValueError, "at least one row"),
        "rows-above-the-ceiling": (_host_operands(kcfg.MAX_ROWS + 1, own=False), NotImplementedError, "serves at most 8192 rows per call; got 8193"),
        "scale-two-elements": (dict(base, scale=torch.ones(2)), ValueError, r"scale must be one fp32 element \(0-d or \[1\]\); got \(2,\)"),
        "scale-empty": (dict(base, scale=torch.ones(0)), ValueError, "scale must be one fp32 element"),
        "codes-too-few-rows": (dict(base, codes=base["codes"][:2]), ValueError, r"codes must be \[>= 3, 2560\]; got \(2, 2560\)"),
        "codes-full-width": (dict(base, codes=torch.zeros(3, WIDTH, dtype=U8)), ValueError, r"codes must be \[>= 3, 2560\]"),
        "codes-1d": (dict(base, codes=base["codes"].reshape(-1)), ValueError, r"codes must be \[>= 3, 2560\]"),
        "scales-row-major-height": (dict(base, scales=torch.zeros(3, BLOCKS, dtype=E4M3)), ValueError, r"scales must be \[>= 128, 320\]; got \(3, 320\)"),
        "scales-other-width": (dict(base, scales=torch.zeros(128, BLOCKS // 2, dtype=E4M3)), ValueError, r"scales must be \[>= 128, 320\]"),
        "scales-one-band-for-129-rows": (
            dict(_host_operands(129, own=False), scales=torch.zeros(128, BLOCKS, dtype=E4M3)),
            ValueError,
            r"scales must be \[>= 256, 320\]",
        ),
        "x-not-contiguous": (dict(base, x=wide[:, ::2]), NotImplementedError, r"needs x contiguous .*got strides \(10240, 2\)"),
        "codes-not-contiguous": (dict(base, codes=torch.zeros(3, WIDTH, dtype=U8)[:, ::2]), NotImplementedError, "needs codes contiguous"),
        "scales-not-contiguous": (dict(base, scales=torch.zeros(128, 2 * BLOCKS, dtype=E4M3)[:, ::2]), NotImplementedError, "needs scales contiguous"),
        "x-misaligned": (
            dict(base, x=_misaligned(BF16, (3, WIDTH), 4)),
            ValueError,
            r"x must start at a 16-byte aligned address for its 128-bit loads, got data_ptr % 16 = 8",
        ),
        "codes-misaligned": (dict(base, codes=_misaligned(U8, (3, WIDTH // 2), 8)), ValueError, "codes must start at a 16-byte aligned address"),
        "scales-misaligned": (dict(base, scales=_misaligned(E4M3, (128, BLOCKS), 4)), ValueError, "scales must start at a 16-byte aligned address"),
        "scale-misaligned": (dict(base, scale=_misaligned_scale()), ValueError, r"scale must start at a 4-byte aligned address for its 32-bit load"),
        "codes-overlaps-x": (dict(base, x=over_x, codes=over_codes), ValueError, "codes must not overlap x"),
        "scales-overlaps-codes": (
            dict(base, codes=raw[160 : 160 + 3 * (WIDTH // 2)].reshape(3, WIDTH // 2), scales=band),
            ValueError,
            "codes must not overlap scales",
        ),
        "scales-overlaps-scale": (
            dict(base, scale=raw[64:68].view(torch.float32), scales=band),
            ValueError,
            "scales must not overlap scale",
        ),
    }
    return cases


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("name", sorted(_mutations()))
def test_typed_declines_name_the_operand(name):
    """One mutation per decline: the type, and a message that names the operand and what it must be.  Every decline is raised by
    host metadata arithmetic, before any DSL import, compile or launch."""
    ops, error, pattern = _mutations()[name]
    with pytest.raises(error, match=pattern):
        _check(ops, device_cc=(10, 0))
    with pytest.raises(error, match=pattern):
        entry.check_binding(_cfg(), ops["x"], ops["scale"], ops.get("codes"), ops.get("scales"))


@pytest.mark.cpu_only_test
def test_binding_check_requires_every_operand_on_the_given_device():
    ops = _host_operands()
    with pytest.raises(ValueError, match=r"every operand must live on one device, the entry's \(cuda:0\); x is on cpu"):
        entry.check_binding(_cfg(), ops["x"], ops["scale"], device=torch.device("cuda", 0))
    with pytest.raises(ValueError, match=r"every operand must live on one device, x's \(cpu\); scale is on meta"):
        entry.check_binding(_cfg(), ops["x"], torch.ones(1, device="meta"))  # no device given: the operands share x's
    assert entry.check_binding(_cfg(), ops["x"], ops["scale"], ops["codes"], ops["scales"], device="cpu") == 3


@pytest.mark.cpu_only_test
def test_declines_an_operand_that_overlaps_an_entry_owned_output():
    """An output the call does not pass is the entry's own buffer of the row count, and a tensor an earlier call returned can come
    back as an operand: a ``scale`` that lives inside the entry-owned ``codes`` (or ``scales``) is declined by name BEFORE the compile
    and the launch; with that output passed by the caller the same binding is checked like any other.  A CPU entry: nothing compiles."""
    k = make_entry("cpu")
    ops = _host_operands(own=False)
    owned = k.outputs(3)
    assert tuple(owned["codes"].shape) == (3, WIDTH // 2) and tuple(owned["scales"].shape) == (128, BLOCKS)
    assert bool((owned["scales"].view(U8) == 0).all()), "an entry-owned scale buffer is zero-filled"
    inside_codes = owned["codes"].reshape(-1)[:4].view(torch.float32)
    with pytest.raises(ValueError, match="the entry-owned codes must not overlap scale .*pass a caller-owned codes"):
        k(ops["x"], inside_codes)
    inside_scales = owned["scales"].view(U8).reshape(-1)[512:516].view(torch.float32)
    with pytest.raises(ValueError, match="the entry-owned scales must not overlap scale"):
        k(ops["x"], inside_scales)
    with pytest.raises(ValueError, match="the entry-owned scales must not overlap codes"):
        k(ops["x"], ops["scale"], codes=owned["scales"].view(U8).reshape(-1)[: 3 * (WIDTH // 2)].reshape(3, WIDTH // 2))
    with pytest.raises(NotImplementedError, match="serves CUDA devices only"):  # the checks passed: the next gate is the device's
        k(ops["x"], ops["scale"])
    assert not k.compiled


@pytest.mark.cpu_only_test
def test_compile_and_outputs_decline_a_bad_row_count():
    k = make_entry("cpu")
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


@pytest.mark.cpu_only_test
def test_outputs_records_the_initialization_before_the_pair_is_published(monkeypatch):
    """The record of a pair's initialization, on stand-ins (no device): under the entry's device ``codes`` is allocated,
    ``scales`` is zero-filled, and only THEN the event is recorded on the stream that is current at that moment -- with the byte
    range of both tensors, and BEFORE the pair is in the entry's table (a host thread that finds the tensors finds the record).
    A second ``outputs`` of the row count allocates and records nothing and returns a COPY of the entry's table over the same
    tensors; inside a stream capture the pair is allocated and nothing is recorded (the fill is a node of the captured graph);
    an entry on a device without streams records nothing.  The records are the device's (``init_order.pending_of``), which
    every entry of the device walks."""
    s = stand_ins(monkeypatch)
    dev = torch.device("cuda", 5)
    host_allocations(monkeypatch, dev, s.calls)
    monkeypatch.setattr(entry, "device_context", init_order.device_context)  # the stand-in: the pair is allocated under the entry's device
    k, records = make_entry(dev), init_order.pending_of(dev)
    published, real = [], init_order.record
    monkeypatch.setattr(init_order, "record", lambda pending, tensors: (published.append(dict(k.buffers)), real(pending, tensors)))
    pair = k.outputs(3)
    recorded = [("enter", dev), ("record", 100), ("leave", dev)]
    assert s.calls == [("enter", dev), ("empty", (3, WIDTH // 2)), ("zeros", (128, BLOCKS)), *recorded, ("leave", dev)]
    assert published == [{}], "the record is made before the pair is in the entry's table"
    ((_, handle, spans),) = records.values()
    assert handle == 100 and spans == spans_of(pair.values())
    assert bool((pair["scales"].view(U8) == 0).all()) and pair["scales"].dtype == E4M3 and pair["codes"].dtype == U8
    s.calls.clear()
    again = k.outputs(3)
    assert again is not pair and again is not k.buffers[3] and all(again[name] is pair[name] for name in ("codes", "scales"))
    assert not s.calls and len(records) == 1, "the pair of a row count is allocated and recorded once"
    s.capturing.add(100)
    k.outputs(4)
    assert [what for what, _ in s.calls] == ["enter", "empty", "zeros", "enter", "leave", "leave"] and 4 in k.buffers and len(records) == 1
    host = make_entry("cpu")
    host.outputs(3), host.outputs(4)
    assert not init_order.pending_of(host.device), "an entry on a device without streams records no initialization"


def _launch_intercepted(monkeypatch):
    """``(stand-ins, entry, the device's records)``: a host entry whose launch is intercepted; ``_flat`` hands a tensor through."""
    s = stand_ins(monkeypatch)
    k = make_entry("cpu")
    monkeypatch.setattr(entry, "_flat", lambda t: t)
    k.compiled[k.key()] = lambda *args: s.calls.append(("launch", int(args[-1])))
    return s, k, init_order.pending_of(k.device)


@pytest.mark.cpu_only_test
def test_a_call_orders_its_launch_behind_a_pending_record_over_any_output_it_writes(monkeypatch):
    """The wiring, on stand-ins with the launch intercepted (no device): IN FRONT of the launch and on the LAUNCH stream, a call
    is ordered behind a pending record of its device over the bytes of an output it WRITES -- passed, or the entry's own of
    the row count -- and behind none over an operand it only reads; without a record nothing but the launch happens.  An
    entry that holds no pair orders its launch into a passed output the same way: the records are the device's."""
    s, k, records = _launch_intercepted(monkeypatch)
    ops, owned = _host_operands(3), k.outputs(3)

    def ordering_of_a_call(over=None, by=k, **change):
        records.clear()
        event = s.Event(False)
        if over is not None:
            records[0] = (event, 7, spans_of((over,)))
        s.calls.clear()
        call = dict(ops, **change)
        by(call["x"], call["scale"], call["codes"], call["scales"])
        return [c for c in s.calls if c[0] in ("wait_event", "launch")], [("wait_event", 100, event), ("launch", 100)]

    for name in ("codes", "scales"):
        got, ordered = ordering_of_a_call(ops[name])
        assert got == ordered, f"a record over the passed {name}"
        got, ordered = ordering_of_a_call(owned[name], **{name: None})
        assert got == ordered, f"a record over the entry-owned {name}"
    for name in ("x", "scale"):
        assert ordering_of_a_call(ops[name])[0] == [("launch", 100)], f"{name} is only read"
    assert ordering_of_a_call()[0] == [("launch", 100)] and s.calls == [("launch", 100)], "without a record: the launch alone"
    another = make_entry("cpu")
    another.compiled[another.key()] = k.compiled[k.key()]
    got, ordered = ordering_of_a_call(ops["scales"], by=another)
    assert got == ordered and not another.buffers, "a passed output, by an entry that holds no pair"


@pytest.mark.cpu_only_test
def test_a_launch_is_ordered_by_the_bytes_it_writes_of_its_resolved_outputs(monkeypatch):
    """WHICH bytes a call is ordered by, on stand-ins with the launch intercepted (no device), HOWEVER the tensor reached the
    call: the code bytes of the live rows (rows past the call's are not written) and the whole padded scale bands of the
    outputs as RESOLVED for the call -- the entry's own pair, taller caller-owned tensors, views, slices that start inside the
    pair of another row count, the scale bytes of a pair bound as the call's codes.  A pending record over the first or over
    the last such byte orders the launch; one over the byte behind the last, where that byte is the operand's, does not."""
    s, k, records = _launch_intercepted(monkeypatch)
    x, scale = _host_operands(3, own=False).values()
    own, big, mine = k.outputs(3), k.outputs(200), _host_operands(3, extra_rows=2)
    code_bytes, band_bytes = 3 * (WIDTH // 2), 128 * BLOCKS

    def ordered_behind(byte, codes, scales):
        """Whether a call of three rows with these outputs waits for a pending record over the ONE byte at ``byte``."""
        records.clear()
        records[0] = (s.Event(False), 7, ((byte, byte + 1),))
        s.calls.clear()
        k(x, scale, codes, scales)
        return [c[0] for c in s.calls if c[0] in ("wait_event", "launch")] == ["wait_event", "launch"]

    def written(label, codes, scales, bound=None, taller=()):
        """``bound``: the tensors the call writes when they are not the ones it passes (the entry's own); ``taller``: the
        outputs that hold bytes of their own behind the written ones."""
        at = dict(codes=(codes if bound is None else bound["codes"]).data_ptr(), scales=(scales if bound is None else bound["scales"]).data_ptr())
        for name, size in (("codes", code_bytes), ("scales", band_bytes)):
            assert ordered_behind(at[name], codes, scales), f"{label}: the first byte the launch writes of {name}"
            assert ordered_behind(at[name] + size - 1, codes, scales), f"{label}: the last byte the launch writes of {name}"
            if name in taller:
                assert not ordered_behind(at[name] + size, codes, scales), f"{label}: the byte behind the last written one of {name}"

    written("the entry's own pair", None, None, bound=own)
    assert mine["codes"].shape[0] == 5 and mine["scales"].numel() > band_bytes
    written("taller caller-owned outputs", mine["codes"], mine["scales"], taller=("codes", "scales"))
    views = dict(codes=own["codes"][:], scales=own["scales"].view(U8)[:].view(E4M3))
    assert views["codes"] is not own["codes"] and views["scales"] is not own["scales"]
    written("views of the entry's own pair", **views)
    inside = dict(codes=big["codes"][100:], scales=big["scales"][128:])
    assert inside["codes"].data_ptr() > big["codes"].data_ptr() and inside["scales"].data_ptr() > big["scales"].data_ptr()
    written("slices that start inside the pair of another row count", **inside, taller=("codes",))
    over_scales = big["scales"].view(U8).reshape(32, WIDTH // 2)  # the scale bytes of a pair, bound as the call's CODES
    written("the scale bytes of a pair as the call's codes", over_scales, mine["scales"], taller=("codes", "scales"))


@pytest.mark.cpu_only_test
def test_a_device_without_a_record_costs_a_call_one_truth_test(monkeypatch):
    """The steady state, on stand-ins with the launch intercepted (no device): while the entry's device holds no record a call
    -- with the entry-owned pair or with caller-owned outputs -- reads the truth of the device's records and nothing else of
    the ordering.  The ordering step, a record and the range arithmetic of the ordering raise here if they are entered,
    whatever the records of ANOTHER device hold."""
    s, k, records = _launch_intercepted(monkeypatch)
    ops = _host_operands(3)

    def calls():
        k(ops["x"], ops["scale"])
        k(ops["x"], ops["scale"], ops["codes"], ops["scales"])

    calls()  # the first calls: the entry-owned pair exists behind them
    init_order.pending_of(torch.device("cuda", 6))[0] = (s.Event(False), 7, ((0, 1 << 62),))  # another device's, over every address
    assert not records

    def entered(what):
        def raises(*args, **kwargs):
            raise AssertionError(f"{what} was entered without a record of the device")

        return raises

    for name in ("order_behind", "record", "span"):
        monkeypatch.setattr(init_order, name, entered(f"init_order.{name}"))
    # the entry's ranges come from the function its overlap check calls on every call, not from ``init_order.span``
    monkeypatch.setattr(k, "_launch_writes", entered("the range arithmetic of the ordering"))
    s.calls.clear()
    calls()
    assert s.calls == [("launch", 100), ("launch", 100)], "without a record of the device: the launch alone"


@pytest.mark.cpu_only_test
def test_declines_an_unserved_compute_capability_by_name():
    ops = _host_operands()
    for cc in ((9, 0), (8, 0), (8, 9), (12, 0), (12, 1), (11, 0)):
        with pytest.raises(NotImplementedError, match=rf"serves compute capability 10.x \(SM100-class\); this device is {cc[0]}.{cc[1]}"):
            _check(ops, device_cc=cc)
        assert not entry.cc_supported(cc)
    assert all(entry.cc_supported(cc) for cc in ((10, 0), (10, 3), (10, 7))) and not entry.cc_supported(None)
    assert entry.SUPPORTED_CC_RANGES == ((100, 109),) and entry.DSL_FLOOR == (4, 8, 0) and entry.SM107_MIN_COMPILER == (13, 4)


@pytest.mark.cpu_only_test
def test_declines_cpu_operands_when_no_capability_is_given():
    with pytest.raises(NotImplementedError, match="serves CUDA tensors only; the operands are on cpu"):
        _check(_host_operands())


@pytest.mark.cpu_only_test
def test_compile_declines_an_unserved_part_on_the_entrys_own_path(monkeypatch):
    """The capability decline a CALLER reaches: an entry's calls run the binding checks, and the part is gated in ``compile()``.  On
    MODELLED part facts (an entry for ``cuda:0`` with the device's compute capability patched: no device is touched) ``compile()``,
    ``compile(rows)`` and the first call on an unserved part are the typed decline by name, in front of the DSL gates, and nothing is
    compiled or allocated.  A served capability passes this gate and reaches the next one (the DSL, modelled as missing)."""
    from cudnn.frost import buffers

    ops = _host_operands(own=False)
    for cc in ((12, 0), (9, 0), (8, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
        k = make_entry("cuda:0")
        text = rf"serves compute capability 10\.x \(SM100-class\); this device is {cc[0]}\.{cc[1]}"
        for rows in (None, 3):
            with pytest.raises(NotImplementedError, match=text):
                k.compile(rows)
        with monkeypatch.context() as bound:  # the first call compiles: with the binding checks stood in for, it reaches the same gate
            bound.setattr(entry, "check_binding", lambda *args, **kwargs: 3)
            with pytest.raises(NotImplementedError, match=text):
                k(ops["x"], ops["scale"])
        assert not k.compiled and not k.buffers and not k._buffer_views, "a declined compile builds and allocates nothing"
    monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))
    for cc in ((10, 0), (10, 3), (10, 7)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
        k = make_entry("cuda:0")
        with pytest.raises(NotImplementedError, match="requires nvidia-cutlass-dsl >= 4.8.0; the CuTe DSL is not installed"):
            k.compile()
        assert not k.compiled and not k.buffers


@pytest.mark.cpu_only_test
def test_width_17408_is_served_by_class_and_declined_elsewhere_by_name(monkeypatch):
    """Width 17408 is served on the compute capabilities of the entry's ``WIDTH_CC`` -- 10.0 and 10.7 -- and declined BY NAME on
    every other 10.x part, which keeps serving width 5120: the accept / reject pair of each class, in ``check_support`` and on the
    path a caller reaches (``compile()``, ``compile(rows)`` and the first call, on modelled part facts: no device is touched).
    The reject half holds 10.3 and two minors no list names (10.1, 10.9): the list ADMITS, so a part it does not name is declined
    whatever its minor.  The decline names the listed capabilities, the part, and what lists a capability for the width; it sits
    behind the class gate and in front of the DSL gates, and a declined compile builds and allocates nothing."""
    from cudnn.frost import buffers

    assert entry.WIDTH_CC == {WIDE_WIDTH: ((10, 0), (10, 7))}
    narrow, wide = _host_operands(), _host_operands(width=WIDE_WIDTH)
    listed, unlisted = ((10, 0), (10, 7)), ((10, 3), (10, 1), (10, 9))

    def text(cc):
        here = rf"{cc[0]}\.{cc[1]}"
        served = rf"serves width 17408 on compute capability 10\.0, 10\.7; this device is {here}\. "
        return served + rf".* device tests at that width have passed on it, and they have not on {here}$"

    for cc in listed:
        assert _check(wide, WIDE_WIDTH, device_cc=cc) == 3 and entry.width_cc_error(WIDE_WIDTH, cc) is None
    for cc in unlisted:
        with pytest.raises(NotImplementedError, match=text(cc)):
            _check(wide, WIDE_WIDTH, device_cc=cc)
    assert all(_check(narrow, device_cc=cc) == 3 and entry.width_cc_error(WIDTH, cc) is None for cc in listed + unlisted)
    with pytest.raises(NotImplementedError, match=r"serves compute capability 10\.x \(SM100-class\); this device is 9\.0"):
        _check(wide, WIDE_WIDTH, device_cc=(9, 0))  # another class is declined as a class
    for cc in unlisted:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
        k = make_entry("cuda:0", width=WIDE_WIDTH)  # the entry constructs: the part is known at compile()
        for rows in (None, 3):
            with pytest.raises(NotImplementedError, match=text(cc)):
                k.compile(rows)
        with monkeypatch.context() as bound:  # the first call compiles: with the binding checks stood in for, it reaches the same gate
            bound.setattr(entry, "check_binding", lambda *args, **kwargs: 3)
            with pytest.raises(NotImplementedError, match=text(cc)):
                k(wide["x"], wide["scale"])
        with monkeypatch.context() as bound:  # in front of the DSL gates: the width's decline is the one a part without a DSL reads
            bound.setattr(buffers, "_DSL_STATE", (False, None))
            with pytest.raises(NotImplementedError, match=text(cc)):
                k.compile()
        assert not k.compiled and not k.buffers and not k._buffer_views, "a declined compile builds and allocates nothing"
    monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))  # a served (width, part) pair passes the gate and reaches the next one
    for width, ccs in ((WIDTH, unlisted), (WIDE_WIDTH, listed)):
        for cc in ccs:
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
            k = make_entry("cuda:0", width=width)
            with pytest.raises(NotImplementedError, match="requires nvidia-cutlass-dsl >= 4.8.0; the CuTe DSL is not installed"):
                k.compile()
            assert not k.compiled and not k.buffers


@pytest.mark.cpu_only_test
def test_compile_key_is_plan_time_only():
    """One key per entry whatever the row count; it changes with each field of the config."""
    k = make_entry("cpu", (True, None))
    assert k.key() == (k.cfg,) and all(k.cfg_for(rows) is k.cfg for rows in (1, 17, kcfg.MAX_ROWS))
    keys = {k.key()}
    for change in (dict(PDL_RELEASE=False), dict(PDL=False, PDL_RELEASE=False), dict(WIDTH=2048), dict(WIDTH=WIDE_WIDTH), dict(SOURCE=SWIGLU)):
        keys.add((replace(k.cfg, **change),))
    assert len(keys) == 6
    assert [f.name for f in fields(kcfg.Cfg)] == ["WIDTH", "PDL", "PDL_RELEASE", "SOURCE"], "the thread blocks a row are derived: no field of the form"
    with pytest.raises(NotImplementedError, match="at most 8192 rows"):
        k.cfg_for(kcfg.MAX_ROWS + 1)


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the launch facts (cudnn.frost.launch_facts) -- the symbol of the compiled form, the form as plain data, the launch shape
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("width", WIDTHS, ids=wid)
@pytest.mark.parametrize("arm, arm_id", list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS)), ids=LAUNCH_ARM_IDS)
def test_launch_facts_equal_the_configuration_arithmetic_at_every_row_count(arm, arm_id, width):
    """EVERY served row count, 1 .. 8192, per launch arm and served width: one thread block per row of ``width / 16`` threads at
    width 5120, two per row of ``width / 32`` threads each at width 17408, and NO shared memory; the form is the config's fields
    -- nothing else, because the compile key is the config alone."""
    k = make_entry("cpu", arm, width)
    want_form = asdict(k.cfg)
    assert want_form == dict(WIDTH=width, PDL=bool(arm[0]), PDL_RELEASE=arm_id == "wait-release", SOURCE=None)
    row_ctas, threads = LAUNCH_OF_WIDTH[width]
    assert row_ctas * threads * BLOCK == width
    for rows in range(1, kcfg.MAX_ROWS + 1):
        shape = k.launch_shape_for(rows)
        assert shape == ((rows, row_ctas, 1), (threads, 1, 1), 0), (rows, shape)
        assert all(type(v) is int for v in (*shape.grid, *shape.block, shape.shared_memory)), shape
        assert k.form_for(rows) == want_form, rows
    assert k.kernel_symbols_for(1) == () == k.kernel_symbols_for(kcfg.MAX_ROWS), "nothing is compiled: no symbol"


@pytest.mark.cpu_only_test
def test_launch_facts_are_plain_fresh_and_decline_an_unserved_row_count():
    k = make_entry("cpu", (True, None))
    form = k.form_for(7)
    assert json.loads(json.dumps(form)) == form and type(form) is dict
    form["WIDTH"] = "edited"
    assert k.form_for(7)["WIDTH"] == WIDTH and k.cfg.WIDTH == WIDTH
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


@pytest.mark.cpu_only_test
def test_kernel_symbol_is_that_of_the_compiled_form_at_every_row_count():
    k = make_entry("cpu")
    assert k.kernel_symbols_for(1) == () == k.kernel_symbols_for(kcfg.MAX_ROWS)
    k.compiled[(replace(k.cfg, PDL=True),)] = _CompiledStandIn(SYMBOL + "other_0")
    assert k.kernel_symbols_for(1) == (), "a form the entry does not run is not named"
    k.compiled[k.key()] = _CompiledStandIn(SYMBOL + "A_0")
    assert all(k.kernel_symbols_for(rows) == (SYMBOL + "A_0",) for rows in (1, 2, 160, kcfg.MAX_ROWS))
    k.compiled[k.key()] = object()
    with pytest.raises(NotImplementedError, match=r"the FP4 row quantization decode step: the installed CuTe DSL .* does not expose the kernel symbols"):
        k.kernel_symbols_for(1)


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the DSL gates (installed -> version floor -> the part's target -> the compiler that assembles it)
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.cpu_only_test
def test_declines_a_dsl_below_the_floor_by_version(monkeypatch):
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.7.1")))
    for msg in (entry._dsl_version_error(), entry._dsl_error((10, 3)), entry._dsl_error((10, 7))):
        assert "requires nvidia-cutlass-dsl >= 4.8.0" in msg and "found 4.7.1" in msg
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))
    assert entry._dsl_version_error() is None


@pytest.mark.cpu_only_test
def test_declines_a_missing_dsl(monkeypatch):
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))
    for msg in (entry._dsl_version_error(), entry._dsl_error((10, 3))):
        assert "requires nvidia-cutlass-dsl >= 4.8.0" in msg and "not installed" in msg


@pytest.mark.cpu_only_test
def test_declines_a_dsl_without_the_parts_target_by_name(monkeypatch):
    """A version floor does not guarantee the part's target: with the version gate passed and a DSL whose target list lacks ``sm_107a``
    cc 10.7 is declined naming the target and the DSL found, cc 10.3 is admitted.  The version gate runs first: the target probe
    (the first gate that imports the DSL) is never reached under a too-old DSL."""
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


@pytest.mark.cpu_only_test
def test_declines_a_compiler_that_rejects_the_parts_target(monkeypatch):
    """cc 10.7 under a DSL whose compiler is the CUDA 12 toolchain flavour: declined BEFORE JIT, naming the compiler found and the one
    required.  cc 10.0 / 10.3 are served by both flavours."""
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
# host-only: exports, the import boundary, where the kernel's instructions come from
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.cpu_only_test
def test_cudnn_level_export_resolves_to_the_entry():
    import importlib

    assert cudnn.RowQuantizeFp4Decode is entry.RowQuantizeFp4Decode
    family = importlib.import_module("cudnn.row_quantize")
    frost = importlib.import_module("cudnn.row_quantize.frost")
    assert family.RowQuantizeFp4Decode is entry.RowQuantizeFp4Decode
    assert frost.RowQuantizeFp4Decode is entry.RowQuantizeFp4Decode and frost.Cfg is kcfg.Cfg
    assert "RowQuantizeFp4Decode" in cudnn._LAZY_OPTIONAL_IMPORTS and "RowQuantizeFp4Decode" in cudnn._OPTIONAL_DEPENDENCY_INSTALL_HINTS
    assert entry.NAME == kcfg.NAME and set(entry.__all__) >= {"RowQuantizeFp4Decode", "check_binding", "check_support", "cc_supported", "make_cfg"}
    for module in (family, frost):
        with pytest.raises(AttributeError):
            module.NoSuchName


@pytest.mark.cpu_only_test
def test_reference_separates_the_scale_associations():
    """WHY the reference's scale list holds three constructed scales.  The scale byte is a function of (block maximum, global scale)
    alone, and a bf16 block maximum has 32,640 finite non-negative patterns.  Counted over all of them, per global scale: how many
    maxima get ANOTHER scale byte when the product is formed as ``(amax x gs) x fp32(1/6)``, as ``amax x (gs x fp32(1/6))`` or as
    ``(amax / 6) x gs`` instead of the definition's ``gs x (amax x fp32(1/6))``, and when the constant is one fp32 unit lower or
    higher.  Under each of the eight plain scales: NONE for the three associations -- reference cells under those scales cannot fail
    for a kernel that associates differently -- and under the two that are not powers of two none for the constant either.  Under the
    three constructed scales tens of maxima each.  Whoever removes those three from the list is told here what the reference cells
    then no longer see."""
    want_plain = {bits: ([0, 0, 0], [63, 63] if bits in POWER_OF_TWO_SCALE_BITS else [0, 0]) for bits in PLAIN_SCALE_BITS}
    want_constructed = {0x41BFFFFF: ([45, 30, 30], [30, 79]), 0x4219999A: ([47, 16, 17], [64, 16]), 0x41DB6DB6: ([31, 46, 16], [46, 64])}
    assert set(want_constructed) == set(CONSTRUCTED_SCALE_BITS) and SCALE_BITS == PLAIN_SCALE_BITS + CONSTRUCTED_SCALE_BITS
    assert set(POWER_OF_TWO_SCALE_BITS) < set(PLAIN_SCALE_BITS) and ODD_SCALE_BITS not in POWER_OF_TWO_SCALE_BITS
    for bits, (associations, constant) in {**want_plain, **want_constructed}.items():
        definition = maxima_scale_bytes(bits)
        assert definition.numel() == BF16_FINITE == 32640 and int(definition[0]) == 0
        got = [int((maxima_scale_bytes(bits, chain) != definition).sum()) for chain in ("amax_gs_first", "gs_sixth_first", "divide_by_six")]
        off = [int((maxima_scale_bytes(bits, sixth_bits=FP4_MAX_RCP_BITS + step) != definition).sum()) for step in (-1, 1)]
        assert got == associations and off == constant, f"{scale_id(bits)}: associations {got} (want {associations}), constant {off} (want {constant})"
        assert bool((definition[1:] >= definition[:-1]).all()), "the scale byte is monotone in the block maximum"


@pytest.mark.cpu_only_test
def test_operand_builders_enumerate_what_they_state():
    """The two enumerating operands, on the host.  ``all_maxima_operand``: 102 rows, block ``k`` has the bf16 pattern ``k`` as its
    maximum magnitude, at element ``k % 16``, for every finite pattern.  ``code_domain_operand`` under the non-power-of-two plain
    scale: every scale byte 0 .. 0x7E occurs; every block's maximum is its element 0; per scale byte the elements 1 .. 15 run
    through every positive bf16 pattern up to that maximum; the second half of the rows is the first with those elements negated."""
    x = all_maxima_operand()
    assert tuple(x.shape) == (102, WIDTH) and x.dtype == BF16
    magnitude = (x.view(torch.int16).to(torch.int32) & 0x7FFF).reshape(-1, BLOCK)
    k = torch.arange(BF16_FINITE)
    assert torch.equal(magnitude.amax(dim=1), k.to(torch.int32)) and torch.equal(magnitude[k, k % BLOCK], k.to(torch.int32))
    assert bool(torch.isfinite(x.float()).all())
    scale = scale_tensor(ODD_SCALE_BITS, "cpu")
    assert torch.equal(scale_bytes(x, scale).reshape(-1), maxima_scale_bytes(ODD_SCALE_BITS))
    domain = code_domain_operand(ODD_SCALE_BITS)
    rows = domain.shape[0]
    assert rows == 854 and rows % 2 == 0 and rows <= kcfg.MAX_ROWS, rows
    patterns = (domain.view(torch.int16).to(torch.int32) & 0xFFFF).reshape(rows, BLOCKS, BLOCK)
    half = rows // 2
    assert torch.equal(patterns[:half, :, 0], patterns[half:, :, 0]) and bool((patterns[:half] < 0x8000).all())
    live = patterns[:half, :, 1:] != 0
    assert torch.equal(patterns[half:, :, 1:], patterns[:half, :, 1:] | 0x8000)
    assert bool((patterns[:half, :, 1:] <= patterns[:half, :, :1]).all()), "element 0 is the block's maximum"
    block_bytes = scale_bytes(domain[:half], scale)
    assert set(block_bytes.unique().tolist()) == set(range(0x7F)), "every scale byte occurs"
    by_pattern = maxima_scale_bytes(ODD_SCALE_BITS)
    for byte in (0, 1, 0x40, 0x7E):
        hi = int((by_pattern == byte).nonzero().max())
        of_byte = patterns[:half][block_bytes == byte]
        of_byte = of_byte[of_byte[:, 0] != 0]  # without the zero blocks that fill the last row
        assert bool((of_byte[:, 0] == hi).all())
        assert set(of_byte[:, 1:].reshape(-1).tolist()) == set(range(1, hi + 1)), f"scale byte {byte:#x}: every positive pattern up to {hi:#x}"
    assert int(live.sum()) >= 2_045_270, "the enumerated (scale byte, element) pairs of one sign"


@pytest.mark.cpu_only_test
def test_gate_up_case_puts_every_tie_on_a_midpoint_and_binds_to_its_producer():
    """The exact case of the gate / up producer, on the host: its bf16 values quantize under ``2^-8`` with a power-of-two scale in
    EVERY block (eight values, 0.5 .. 64), so the reference holds one code per element; the scaled value of every tie channel is
    one of the seven midpoints of the code grid, each of them in every block and in both signs, and the reference rounds each to
    the EVEN code; the block maximum sits at each of the sixteen positions; the zero-gate channels are zeros of both signs.  And
    the case's operands pass the producer's own binding checks at ``Geometry(5120, 17408)`` in the form the device cell launches
    (the weight interleaved by the producer's loader, the scales in the 128 x 4 layout)."""
    from cudnn.gemm.frost.swiglu_decode import swiglu_fp4_decode as gate_up

    rows = 64
    case = gate_up_tie_case(rows)
    v, ties = case["v"], case["ties"]
    assert tuple(v.shape) == (rows, WIDE_WIDTH) and v.dtype == BF16 and int(ties.sum()) == 7 * WIDE_BLOCKS
    scale = scale_tensor(GATE_UP_SCALE_BITS, "cpu")
    assert float(scale) == 2.0**-8
    stored = scale_bytes(v, scale)
    assert bool(exact_blocks(stored, scale).all()), "every block scale is a non-zero power of two"
    assert sorted(stored.view(E4M3).float().unique().tolist()) == [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    scaled = v.double() * float(scale) / stored.view(E4M3).double().repeat_interleave(BLOCK, dim=1)
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float64)
    on_tie = scaled[:, ties].abs().reshape(rows, WIDE_BLOCKS, 7)
    assert torch.equal(on_tie.sort(dim=2).values, midpoints.expand(rows, WIDE_BLOCKS, 7)), "every midpoint, exactly, in every block of every row"
    assert {(float(m), s) for m in midpoints for s in (1, -1)} == {(abs(q), 1 if q > 0 else -1) for q in scaled[0, ties].tolist()}, "both signs"
    want = exact_codes(v, stored, scale)
    assert set((want[:, ties] & 7).unique().tolist()) == {0, 2, 4, 6}, "a tie rounds to the even code"
    blocks = v.float().reshape(rows, WIDE_BLOCKS, BLOCK)
    assert set(blocks[0].abs().argmax(dim=1).tolist()) == set(range(BLOCK)), "the block maximum sits at each of the sixteen positions"
    assert bool((scaled.abs().reshape(rows, WIDE_BLOCKS, BLOCK).amax(dim=2) == 6.0).all()), "the block maximum is the largest code"
    zeros = v.view(torch.int16).to(torch.int32) & 0xFFFF
    assert int((zeros == 0x0000).sum()) and int((zeros == 0x8000).sum()), "zeros of both signs"
    assert int(((zeros & 0x7FFF) == 0).sum()) == 2 * WIDE_BLOCKS * rows
    geometry = cudnn.gemm.SwigluGeometry(GATE_UP_HIDDEN, WIDE_WIDTH)
    weight, weight_scale = gate_up.interleave_gate_up(case["weight"], atoms_of(case["weight_scale"]))
    assert weight.shape == case["weight"].shape and torch.equal(weight.sort(dim=0).values, case["weight"].sort(dim=0).values)
    out = torch.zeros(rows, WIDE_WIDTH // 2, dtype=U8)
    out_scale = torch.zeros(scale_rows(rows) * WIDE_BLOCKS, dtype=U8)
    one = torch.ones(1, dtype=torch.float32)
    bound = gate_up.check_binding(weight, weight_scale, case["activation"], atoms_of(case["activation_scale"]), one, scale, out, out_scale, geometry=geometry)
    assert bound == rows


GOLDEN_CASES = ("random-rows1", "random-rows8", "structured-rows130", "code-domain-rows854")


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the rendering (the instructions that define the rounding chain), per target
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
    from cudnn.row_quantize.frost import row_quantize_fp4_decode as entry
    from cudnn.row_quantize.frost.kernel import row_quantize_fp4_decode_f16 as mod

    print("COMPILER", int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
    half = lambda: cute.runtime.make_fake_tensor(dtype=cutlass.BFloat16, shape=(cute.sym_int(),), stride=(1,), assumed_align=16)
    byte = lambda: cute.runtime.make_fake_tensor(dtype=cutlass.Uint8, shape=(cute.sym_int(),), stride=(1,), assumed_align=16)
    one = lambda: cute.runtime.make_fake_tensor(dtype=cutlass.Float32, shape=(1,), stride=(1,), assumed_align=4)
    for spec in sys.argv[3:]:
        before = set(os.listdir(dump))
        parts = spec.split("|")
        kind, _, source = parts[0].partition(":")  # "fake" / "bind", and behind a colon the source when it is not the default
        pdl, release = (None if p == "None" else p == "True" for p in parts[1:3])
        width = int(parts[3])
        cfg = entry.make_cfg(width, pdl=pdl, pdl_release=release, source=source or None)
        try:
            if kind == "bind":  # the launch arguments the ENTRY builds from CUDA tensors of that many rows
                import torch

                rows = int(parts[4])
                dev = torch.device("cuda", torch.cuda.current_device())
                k = entry.RowQuantizeFp4Decode(dev, width, pdl=pdl, pdl_release=release, source=source or None)
                views = k._owned_views(rows)
                args = [entry._flat(torch.zeros(rows, cfg.X_COLUMNS, dtype=torch.bfloat16, device=dev)),
                        entry._flat(torch.ones(1, dtype=torch.float32, device=dev)), views["codes"], views["scales"]]
                cute.compile(mod.launch, cfg, *args, cutlass.Int32(rows), make_fake_stream())
            else:
                cute.compile(mod.launch, cfg, half(), one(), byte(), byte(), cutlass.Int32(2), make_fake_stream())
        except Exception as error:  # a target the installed compiler flavour does not assemble: reported, the caller decides
            print("REJECTED", spec, type(error).__name__, " ".join(str(error).split())[:400])
            continue
        for name in sorted(set(os.listdir(dump)) - before):
            print("KEPT", spec, name)
    print("COMPILED", arch)
    """)

_UNSERVED = "Unsupported GPU architecture"  # the DSL's message when its compiler flavour has no such target


def _spec(arm, kind="fake", rows=None, width=WIDTH):
    return "|".join(str(v) for v in (kind, arm[0], arm[1], width) + (() if rows is None else (rows,)))


def _render(tmp_path, arch, specs):
    """Run the probe for ``arch`` in a fresh process (the DSL reads its dump settings once, at the first import); returns the
    compiler's ``(major, minor)``, ``{spec: [kept file paths]}`` and ``{spec: rejection text}``."""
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
            kept.setdefault(spec, []).append(str(dump / name))
        if ln.startswith("REJECTED "):
            _, spec, text = ln.split(" ", 2)
            rejected[spec] = text
    return compiler, kept, rejected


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


def _statements(ptx):
    """The statements of a PTX text from its entry on as token lists: comments dropped, a leading predicate (``@%p1``) removed.
    Inline blocks keep several statements on one line, so the split is on ``;`` and on line ends; braces are separators."""
    out = []
    for line in ptx[ptx.index(".entry") :].splitlines():
        line = line.split("//")[0]
        for stmt in line.replace("{", ";").replace("}", ";").split(";"):
            tokens = stmt.split()
            if tokens and tokens[0].startswith("@"):
                tokens = tokens[1:]
            if tokens:
                out.append(tokens)
    return out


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


#: the opcode counts of EVERY rendering (PTX statements by their first token); the two dependent-launch lines follow the arm
PTX_PINS = {
    "ld.global.b32": 1,  # the global scale: the ONE 32-bit global load
    "ld.global.v4.b32": 2,  # the block's sixteen bf16 values
    "st.global.v2.b32": 1,  # the block's eight code bytes
    "st.global.b8": 1,  # the block's scale byte
    "max.f32": 15,  # the block maximum of sixteen magnitudes
    "abs.f32": 16,
    "mul.f32": 19,  # amax x 1/6, gs x that, value x rcp(gs), sixteen elements x the encode scale
    "cvt.rn.satfinite.e4m3x2.f32": 1,  # the block scale
    "setp.eq.f32": 1,  # the zero rule
    "rcp.approx.ftz.f32": 2,
    "cvt.rn.satfinite.e2m1x2.f32": 8,
}
#: opcode prefixes no rendering holds: a division of any kind, a fused multiply-add, any synchronization or shared-memory access
PTX_ABSENT = ("div.", "fma.", "shfl.", "bar.", "mbarrier", "cp.async", "tcgen05", "ld.shared", "st.shared", "redux.", "atom.", "rsqrt.", "sqrt.")


#: (arch, width) -> {arm id: the rendering from its entry on}: this session's renderings (a cache of what a cell rendered, never an input)
_RENDERED_BODIES = {}
#: rows of one evaluation of a rendering's addresses (a whole number of scale bands)
ADDRESS_SLAB_ROWS = 1024


def _assert_addresses(ptx, what, width=WIDTH, source=None):
    """WHERE the kernel reads and writes, from the PTX of a rendering (``ptx_global_accesses``: the integer address arithmetic
    evaluated for every thread of every thread block of a ``MAX_ROWS`` call, slab by slab of rows).  With ``b`` the block of
    sixteen a thread owns -- its thread index at one thread block a row; ``threads x (the thread block's index in its row) + its
    thread index`` at two -- five global accesses on four distinct kernel parameters: the scale's 32-bit load at byte 0 of its
    own; the two 128-bit loads at the bf16 elements ``row x width + 16 b`` and eight elements on; the 64-bit store at byte
    ``row x width / 2 + 8 b`` of the codes; the byte store at the position of block scale ``(row, b)`` in the 128 x 4 layout
    WRITTEN OUT in the test helpers (``scale_byte_index``) -- and what that store writes is the E4M3 convert's code.  Every block
    of a row is addressed by exactly ONE thread of the grid, so no two threads write one byte.  A row-major scale index, a
    dropped band term, another quarter of the atom, or a second thread block that addresses the first one's blocks FAILS here.

    Under the gate / up source (``source``) the row loads are FOUR, on the one operand: the block's gate values at the bf16
    elements ``row x 2 x width + 16 b + 64 (b // 4)`` and eight elements on, its up values 64 elements behind each -- and the
    four loads of a row's blocks together read every sixteen bytes of the row's ``2 x width`` elements exactly once, so the
    last byte a call reads is the last byte of ``x``.  The stores are those of the default source."""
    parts, threads = LAUNCH_OF_WIDTH[width]
    blocks = parts * threads
    assert blocks * BLOCK == width
    operands = None
    loads = 4 if source else 2
    for first_row in range(0, kcfg.MAX_ROWS, ADDRESS_SLAB_ROWS):  # up to the row ceiling: the largest element, code and scale index a served call forms
        rows = min(ADDRESS_SLAB_ROWS, kcfg.MAX_ROWS - first_row)
        accesses = ptx_global_accesses(ptx, rows, threads, parts, first_row)
        assert sorted(a["op"] for a in accesses) == ["ld.global.b32"] + ["ld.global.v4.b32"] * loads + ["st.global.b8", "st.global.v2.b32"], what
        lost = [a["op"] for a in accesses if a["param"] is None]
        assert not lost, f"{what}: the address of {lost} is not followed by the reader (an instruction it does not evaluate feeds it)"
        by_op = {a["op"]: a for a in accesses}
        row = torch.arange(first_row, first_row + rows, dtype=torch.int64).reshape(-1, 1)
        block = torch.arange(blocks, dtype=torch.int64).reshape(1, -1)  # thread block by thread block of a row: its blocks in order
        element = row * (2 * width) + block * BLOCK + (block // 4) * SWIGLU_HALF if source else row * width + block * BLOCK

        def at(access, want, name, distinct=False):
            got = access["offset"].expand(rows, parts, threads).reshape(rows, blocks)
            differing = got != want.expand(rows, blocks)
            first = tuple(int(v) for v in differing.nonzero()[0]) if bool(differing.any()) else None
            assert first is None, (
                f"{what}: {name} addresses another byte for {int(differing.sum())} of {rows * blocks} (row, block) pairs of rows "
                f"{first_row} .. {first_row + rows - 1} (first at row {first_row + first[0]}, block {first[1]}: byte {int(got[first])}, "
                f"want {int(want.expand(rows, blocks)[first])})"
            )
            assert not distinct or got.unique().numel() == got.numel(), f"{what}: two threads address one byte with {name}"

        row_loads = [a for a in accesses if a["op"] == "ld.global.v4.b32"]
        at(by_op["ld.global.b32"], torch.zeros((), dtype=torch.int64), "the scale's load")
        at(row_loads[0], 2 * element, "the first row load", distinct=True)
        at(row_loads[1], 2 * (element + BLOCK // 2), "the second row load", distinct=True)
        if source:
            at(row_loads[2], 2 * (element + SWIGLU_HALF), "the first load of the up values", distinct=True)
            at(row_loads[3], 2 * (element + SWIGLU_HALF + BLOCK // 2), "the second load of the up values", distinct=True)
            read = torch.cat([a["offset"].expand(rows, parts, threads).reshape(rows, blocks) for a in row_loads], dim=1).sort(dim=1).values
            every = torch.arange(0, 4 * width, 16, dtype=torch.int64).reshape(1, -1) + row * (4 * width)
            assert torch.equal(read, every.expand(rows, -1)), f"{what}: the four loads do not read every sixteen bytes of a row of x exactly once"
        at(by_op["st.global.v2.b32"], row * (width // 2) + block * (BLOCK // 2), "the code store", distinct=True)
        at(by_op["st.global.b8"], scale_byte_index(first_row + rows, width)[first_row:], "the scale byte's store", distinct=True)
        seen = [by_op["ld.global.b32"]["param"], row_loads[0]["param"], by_op["st.global.v2.b32"]["param"], by_op["st.global.b8"]["param"]]
        assert (
            all(a["param"] == row_loads[0]["param"] for a in row_loads) and len(set(seen)) == 4
        ), f"{what}: the accesses are not on four distinct operands: {seen}"
        assert operands in (None, seen), what
        operands = seen
    convert = re.search(r"cvt\.rn\.satfinite\.e4m3x2\.f32\s+(\w+)\s*,[^;]*;\s*cvt\.u32\.u16\s+(%\w+)\s*,\s*\1\s*;", ptx)
    assert convert is not None, f"{what}: the E4M3 convert's code register"
    code = convert.group(2)
    assert (
        by_op["st.global.b8"]["value"] == code and len(re.findall(r"[\w.]+\s+" + re.escape(code) + r"\s*,", ptx)) == 1
    ), f"{what}: the scale byte's store writes {by_op['st.global.b8']['value']}, not the E4M3 convert's code {code} (written once)"


def _assert_arm_sites(ops, lines, wait, release, what):
    """The dependent-launch sites, read from the PTX by INSTRUCTION FORM (never by a kernel parameter's number): the one 32-bit
    global load is the scale's; the wait sits in the entry block behind it and in front of both 128-bit loads and both stores; the
    release, where the arm has one, is the very next instruction."""
    scale_load = ops.index("ld.global.b32")
    row_loads = [i for i, op in enumerate(ops) if op == "ld.global.v4.b32"]
    stores = [i for i, op in enumerate(ops) if op.startswith("st.global")]
    assert scale_load < min(row_loads) < min(stores), f"{what}: the scale load, the row loads and the stores are not in that order"
    if not wait:
        assert "griddepcontrol.wait" not in ops and "griddepcontrol.launch_dependents" not in ops, what
        return
    at = ops.index("griddepcontrol.wait")
    assert scale_load < at < min(row_loads), f"{what}: the wait does not sit between the scale load and the first row load"
    text_at = next(i for i, ln in enumerate(lines) if "griddepcontrol.wait" in ln)
    head = lines[next(i for i, ln in enumerate(lines) if ln.strip() == "{") + 1 : text_at]
    assert not any(re.match(r"\s*(\$\w+:|bra\b|call\b|ret\b)", ln) for ln in head), f"{what}: the wait is not in the kernel's entry block"
    assert (ops[at + 1] == "griddepcontrol.launch_dependents") == release, f"{what}: the instruction behind the wait is {ops[at + 1]!r}"
    assert ("griddepcontrol.launch_dependents" in ops) == release, what


@pytest.mark.cpu_only_test
@pytest.mark.host_only(100)
@pytest.mark.parametrize("width", WIDTHS, ids=wid)
@pytest.mark.parametrize("arch, cc", (("sm_100a", (10, 0)), ("sm_103a", (10, 3)), ("sm_107a", (10, 7)), ("sm_120a", None)))
def test_rendering_pins_the_convention(arch, cc, width, tmp_path):
    """Trace-compile the kernel for a target on this box (fake tensors with symbolic extents: no device needed) under the three
    launch arms, at each served width, and pin the instructions that ARE the contract.  ``sm_100a`` / ``sm_103a`` / ``sm_107a``
    are the claimed targets; ``sm_120a`` is rendered to show that the kernel ASSEMBLES there (the entry declines that class).
    The rendering is a property of the kernel and the target: which compute capability the entry serves a width on is the
    entry's list.  The two widths differ in the thread count, in the width's constants and in ONE integer term: the index of the
    thread block in its row is read (``%ctaid.y``) only where a row has two thread blocks.

    In EVERY rendering, exactly (``PTX_PINS``): ONE 32-bit global load (the scale), two 128-bit global loads (the block), one 64-bit
    store (the codes), one byte store (the scale); fifteen ``max.f32`` on sixteen ``abs.f32``; nineteen ``mul.f32``; ONE E4M3 convert,
    the zero rule's one compare, two ``rcp.approx.ftz.f32``, eight E2M1 pair converts; fp32(1/6) once, as the bits ``0x3E2AAAAB``, and
    no reciprocal of a constant; NO division, no fused multiply-add, no shuffle, barrier or shared-memory access of any kind
    (``PTX_ABSENT``), no ``.shared`` declaration; ``.reqntid 320`` (width 5120) or ``.reqntid 544`` (width 17408); the symbol =
    the kernel's name + the form text inside the first 100 characters; four kernel parameters.  THE DEPENDENT-LAUNCH SITES (``_assert_arm_sites``): the wait sits in the entry block,
    behind the scale's load and in front of the first read of the row and of every store; the release is the very next instruction.
    THE ADDRESSES (``_assert_addresses``): the byte every global load and store addresses, evaluated from the PTX for every
    (row, block) of an 8192-row call -- the scale byte at its position in the 128 x 4 layout written out in the test helpers.
    The three arms differ ONLY in the ``griddepcontrol`` blocks.

    With an nvdisasm that decodes the cubin, also the compiled kernel: two ``MUFU.RCP`` and one multiply between them, all three
    PREDICATED (the reciprocals stay inside the zero rule's guard: nothing is speculated across it); nineteen multiplies, none
    ``.FTZ``, one of them by the immediate fp32(1/6); one E4M3 and eight E2M1 converts; one 64-bit and one byte store; no barrier, no
    shuffle, no shared-memory access, no spill; ``ACQBULK`` / ``PREEXIT`` as the arm says, the scale's load in front of ``ACQBULK``
    and every other global access behind it (in a launch arm that waits); and the operand WIRING with the registers kept
    (``row_quantize_fp4_decode_utils.sass_wiring_facts``): which value reaches the scale convert's operands, the association of the
    scale product, the guarded reciprocal chain, the ``+0`` of the zero rule, the element order of the code converts and of the
    store.  A compile failure of a claimed target FAILS; a DSL that does not serve the target (version, target list, compiler)
    SKIPS with the gate's text."""
    if cc is not None:
        msg = entry._dsl_error(cc)
        if msg is not None:
            pytest.skip(msg)
    else:
        msg = entry._dsl_version_error()
        if msg is not None:
            pytest.skip(msg)
        from cutlass.base_dsl.enums import Arch

        try:
            Arch.from_string(arch)
        except Exception:
            pytest.skip(f"this cutlass-dsl has no {arch}")
    cells = list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS))
    row_ctas, threads = LAUNCH_OF_WIDTH[width]
    compiler, kept, rejected = _render(tmp_path, arch, [_spec(arm, width=width) for arm, _ in cells])
    if rejected:
        if cc is None and all(_UNSERVED in text for text in rejected.values()):
            pytest.skip(f"the installed compiler flavour of the DSL (CUDA {compiler[0]}.{compiler[1]}) does not assemble {arch}")
        pytest.fail(f"{arch}: the trace-compile was rejected: {rejected}")
    bodies, decoded = {}, 0
    for arm, arm_id in cells:
        files = kept.get(_spec(arm, width=width), [])
        ptx_files = [f for f in files if f.endswith(".ptx")]
        assert len(ptx_files) == 1, f"{arch} {arm_id}: expected one PTX, kept {files}"
        ptx = Path(ptx_files[0]).read_text()
        lines = ptx.splitlines()
        ops = [tokens[0] for tokens in _statements(ptx)]
        wait, release = arm_id != "plain", arm_id == "wait-release"
        what = f"{arch} width {width} {arm_id} (compiler CUDA {compiler[0]}.{compiler[1]})"
        want = dict(PTX_PINS, **{"griddepcontrol.wait": int(wait), "griddepcontrol.launch_dependents": int(release)})
        got = {op: ops.count(op) for op in want}
        assert got == want, f"{what}: " + ", ".join(f"{k} {got[k]} (want {want[k]})" for k in want if got[k] != want[k])
        stray = sorted({op for op in ops if op.startswith(PTX_ABSENT)})
        assert not stray, f"{what}: {stray}"
        assert sum(op.startswith("ld.global") for op in ops) == 3 and sum(op.startswith("st.global") for op in ops) == 2, f"{what}: another global access"
        assert ".shared" not in ptx and f".target {arch}" in ptx and f".reqntid {threads}, 1, 1" in ptx, what
        assert ptx.count("%ctaid.x") == 1 and ptx.count("%ctaid.y") == int(row_ctas > 1) and "%ctaid.z" not in ptx, f"{what}: the thread block's indices"
        sixth = [tokens for tokens in _statements(ptx) if any("3E2AAAAB" in t.upper() or "1042983595" in t for t in tokens)]
        assert len(sixth) == 1 and sixth[0][0] == "mov.b32", f"{what}: fp32(1/6) as bits, once: {sixth}"
        constant_rcp = [tokens for tokens in _statements(ptx) if tokens[0].startswith("rcp.") and not tokens[-1].startswith("%")]
        assert not constant_rcp, f"{what}: a reciprocal of a constant: {constant_rcp}"
        assert len(re.findall(r"^\s*\.param", ptx, re.M)) == 4, f"{what}: the kernel's parameters"
        symbol = re.search(r"\.entry\s+(\w+)", ptx).group(1)
        head = SYMBOL + str(_cfg(arm, width))
        assert symbol.startswith(head + "_") and len(head) <= 100, f"{what}: the symbol {symbol[:120]} does not carry the form in its first 100 characters"
        _assert_arm_sites(ops, lines, wait, release, what)
        _assert_addresses(ptx, what, width)
        bodies[arm_id] = _body(ptx)
        cubins = [f for f in files if f.endswith(".cubin")]
        sass = _sass(cubins[0]) if cubins else None
        if sass is None:
            continue
        decoded += 1
        code = [re.sub(r"/\*[0-9a-f]+\*/", "", ln).strip() for ln in sass if re.search(r"/\*[0-9a-f]{4}\*/", ln)]
        n = lambda needle: sum(1 for ln in code if needle in ln)  # noqa: E731
        opcode = [next(t for t in ln.split() if not t.startswith("@")) for ln in code]
        assert n("MUFU.RCP") == 2 and sum(ln.startswith("@") and "MUFU.RCP" in ln for ln in code) == 2, f"{what}: two PREDICATED reciprocals in the SASS"
        assert n("FMUL") == 19 and sum(ln.startswith("@") and "FMUL" in ln for ln in code) == 1 and n("FMUL.FTZ") == 0, f"{what}: the multiplies in the SASS"
        assert (
            n("0.16666667163372039795") == 1 and n("MUFU") == 2 and n("FCHK") == 0 and n("FFMA") == 0
        ), f"{what}: the constant; no division, no fused multiply-add"
        assert n("F2FP.SATFINITE.E4M3") == 1 and n("F2FP.SATFINITE.E2M1") == 8, f"{what}: the converts in the SASS"
        assert n("STG.E.64") == 1 and n("STG.E.U8") == 1 and n("STG") == 2 and n("LDG.E.128") == 2 and n("LDG") == 3, f"{what}: the global accesses in the SASS"
        stray = sorted({op for op in opcode if op.startswith(("BAR", "SHFL", "STS", "LDS", "STL", "LDL", "ATOM", "RED"))})
        assert not stray, f"{what}: a barrier, shuffle, shared access or spill in the SASS: {stray}"
        assert n("ACQBULK") == int(wait) and n("PREEXIT") == int(release), what
        order = [op for op in opcode if op.startswith(("LDG", "STG", "ACQBULK", "PREEXIT"))]
        if wait:  # the compiled order: the scale's load, the wait, the release, then every other global access
            want_order = ["LDG.E", "ACQBULK"] + ["PREEXIT"] * int(release) + ["LDG.E.128", "LDG.E.128", "STG.E.64", "STG.E.U8"]
            assert order == want_order, f"{what}: the order of the global accesses and the dependent-launch pair in the SASS: {order}"
        else:  # without a wait the three loads may come in any order, in front of both stores
            assert sorted(order[:3]) == ["LDG.E", "LDG.E.128", "LDG.E.128"] and order[3:] == ["STG.E.64", "STG.E.U8"], f"{what}: {order}"
        facts = sass_wiring_facts(sass)
        assert facts is not None and all(facts.values()), f"{what}: the operand wiring of the compiled kernel: {facts}"
    for arm_id in ("wait", "wait-release"):
        assert _without_pdl_blocks(bodies[arm_id]) == _without_pdl_blocks(
            bodies["plain"]
        ), f"{arch} width {width}: the {arm_id} arm changes more than its griddepcontrol blocks"
    _RENDERED_BODIES[arch, width] = bodies
    if not decoded:
        pytest.skip(f"compiled + PTX pinned for {arch} at width {width}; SASS half skipped: no nvdisasm candidate decodes the target")


def _arm_bodies(tmp_path, arch, width=WIDTH):
    """The three launch arms' renderings of ``arch`` at ``width`` from their entry on (the symbol normalized): rendered once per
    session."""
    if (arch, width) not in _RENDERED_BODIES:
        cells = list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS))
        where = tmp_path / f"{arch}_{width}"
        where.mkdir()
        compiler, kept, rejected = _render(where, arch, [_spec(arm, width=width) for arm, _ in cells])
        assert not rejected, f"{arch} (compiler CUDA {compiler[0]}.{compiler[1]}): the trace-compile was rejected: {rejected}"
        _RENDERED_BODIES[arch, width] = {
            arm_id: _body(Path(next(f for f in kept[_spec(arm, width=width)] if f.endswith(".ptx"))).read_text()) for arm, arm_id in cells
        }
    return _RENDERED_BODIES[arch, width]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("width", WIDTHS, ids=wid)
@pytest.mark.parametrize("arch, cc", (("sm_103a", (10, 3)), ("sm_107a", (10, 7))))
def test_rendering_of_a_claimed_target_is_the_sm_100a_text(arch, cc, width, tmp_path):
    """The kernel is arch-portable PTX: from its entry on (the ``.target`` line sits in the header in front of it) the rendering
    for ``sm_103a`` and for ``sm_107a`` is, line for line, the ``sm_100a`` rendering of the same launch arm and width.  So the
    text whose bytes the device cells check on a cc 10.0 part is the text of the other compute capability 10.x parts; what a
    part of another class adds is its own assembler and its own approximate reciprocal -- the device run that class is owed
    (and, for width 17408, the entry's list of compute capabilities waits for), not another kernel.  A DSL that does not serve
    one of the two targets SKIPS with the gate's text."""
    for target_cc in ((10, 0), cc):
        msg = entry._dsl_error(target_cc)
        if msg is not None:
            pytest.skip(msg)
    reference, other = _arm_bodies(tmp_path, "sm_100a", width), _arm_bodies(tmp_path, arch, width)
    for arm_id in LAUNCH_ARM_IDS:
        want, got = reference[arm_id].splitlines(), other[arm_id].splitlines()
        differing = [i for i, (a, b) in enumerate(zip(want, got)) if a != b]
        assert (
            len(want) == len(got) and not differing
        ), f"{arch} width {width} {arm_id}: the rendering is not the sm_100a text ({len(got)} lines against {len(want)}; {len(differing)} differing" + (
            f", first at line {differing[0]}: {got[differing[0]]!r} against {want[differing[0]]!r})" if differing else ")"
        )


_LAYOUT_PROBE = textwrap.dedent("""
    import json, os, sys
    os.environ["CUTE_DSL_ARCH"] = "sm_100a"  # unconditional: a host function is traced, nothing is assembled or launched
    os.environ["CUDNN_FRONTEND_DISABLE_COMPILED_CACHE"] = "1"
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils.blockscaled_layout as blockscaled_layout

    width, block = int(sys.argv[1]), int(sys.argv[2])
    row_counts = tuple(int(v) for v in sys.argv[3:])
    out = dict(reads={}, one_block=[])

    def evaluate():  # plain Python, run while the host function below is traced: the layout algebra needs a trace
        for rows in row_counts:
            layout = blockscaled_layout.tile_atom_to_shape_SF((rows, width, 1), block)
            out["reads"][str(rows)] = [[int(cute.crd2idx((r, c * block, 0), layout)) for c in range(width // block)] for r in range(rows)]
        layout = blockscaled_layout.tile_atom_to_shape_SF((2, width, 1), block)
        out["one_block"] = [int(cute.crd2idx((1, 7 * block + j, 0), layout)) for j in range(block)]

    @cute.jit
    def trace(rows: cutlass.Constexpr):
        evaluate()

    cute.compile(trace, row_counts)
    print("LAYOUT", json.dumps(out))
    """)


@pytest.mark.cpu_only_test
def test_scale_positions_are_those_a_block_scaled_fp4_multiply_reads(tmp_path):
    """THE LAYOUT, position by position, on the host (the DSL's layout algebra at trace time of a host function, in a fresh
    process: nothing is assembled or launched and no device is needed).  A block-scaled FP4 multiply of this library builds the
    scale layout of an operand of shape ``(rows, width, 1)`` with ``cutlass.utils.blockscaled_layout.tile_atom_to_shape_SF(shape,
    16)`` (``cudnn.SwigluFp4Decode`` binds the scales of both of its operands so).  For EVERY (row, block) of 1, 2 and 129 rows --
    one band and two -- the byte that layout addresses for the block's elements is the byte the entry writes the block's scale to
    (the config's ``scale_byte_offset``: the kernel's index) and the byte the suite's reference reads (``scale_byte_index``: the
    layout written out); the sixteen elements of a block address ONE byte; and of the 640 (row, block) pairs of two rows a
    row-major index names the layout's byte for the first four blocks of row 0 only.  Needs the CuTe DSL; SKIPS with the version
    gate's text without it."""
    msg = entry._dsl_version_error()
    if msg is not None:
        pytest.skip(msg)
    row_counts = (1, 2, 129)
    probe = tmp_path / "layout_probe.py"  # a FILE: the DSL preprocessor re-reads a traced function's source through inspect
    probe.write_text(_LAYOUT_PROBE)
    proc = subprocess.run([sys.executable, str(probe), str(WIDTH), str(BLOCK), *(str(r) for r in row_counts)], capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, f"the layout probe failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-3000:]}"
    out = json.loads(next(ln for ln in proc.stdout.splitlines() if ln.startswith("LAYOUT ")).split(" ", 1)[1])
    cfg = _cfg()
    for rows in row_counts:
        reads = torch.tensor(out["reads"][str(rows)])
        assert tuple(reads.shape) == (rows, BLOCKS)
        writes = torch.tensor([[kcfg.scale_byte_offset(cfg, row, block) for block in range(BLOCKS)] for row in range(rows)])
        differing = reads != writes
        assert not bool(differing.any()), (
            f"{rows} rows: the multiply's layout reads another byte than the entry writes for {int(differing.sum())} of {rows * BLOCKS} "
            f"(row, block) pairs (first at {tuple(int(v) for v in differing.nonzero()[0]) if bool(differing.any()) else None})"
        )
        assert torch.equal(writes, scale_byte_index(rows)), f"{rows} rows: the entry's index is not the layout written out in the test helpers"
        assert int(writes.max()) < scale_rows(rows) * BLOCKS and writes.unique().numel() == writes.numel(), f"{rows} rows: distinct bytes inside the buffer"
    two_rows = torch.tensor(out["reads"]["2"])
    assert set(out["one_block"]) == {int(two_rows[1, 7])}, "the sixteen elements of a block address one scale byte"
    row_major = torch.arange(2 * BLOCKS).reshape(2, BLOCKS)
    same = (two_rows == row_major).nonzero().tolist()
    assert same == [[0, 0], [0, 1], [0, 2], [0, 3]], f"a row-major index names the layout's byte at {same}"


@pytest.mark.cpu_only_test
def test_wiring_reader_refuses_a_miswired_kernel():
    """The reader of the compiled kernel's wiring can FAIL: on a correct disassembly of the kernel's shape every fact holds (also
    with the stored words moved through register copies, exchanged copies being a wrong word order), and each
    of ten one-line changes -- swapped nibbles of one code byte, the two stored words exchanged, the first reciprocal taken of the
    scale value instead of the global scale, an unpredicated reciprocal, an unpredicated multiply between the reciprocals, the
    product in the scale convert's upper slot, the constant multiplied into the global scale first, the constant one unit lower, a
    ``-0`` else value, a ``.FTZ`` multiply -- turns its own fact false.  Host-only, on a fixed text: no compiler."""
    good = textwrap.dedent("""
        /*0050*/ LDG.E R14, desc[UR4][R14.64] ;
        /*0060*/ ACQBULK ;
        /*00c0*/ PREEXIT ;
        /*00e0*/ LDG.E.128 R8, desc[UR4][R16.64] ;
        /*00f0*/ LDG.E.128 R4, desc[UR4][R16.64+0x10] ;
        /*0110*/ PRMT R16, RZ, 0x5410, R10.reuse ;
        /*0120*/ PRMT R15, RZ, 0x7610, R10 ;
        /*0130*/ PRMT R17, RZ, 0x5410, R11 ;
        /*0140*/ PRMT R18, RZ, 0x7610, R11 ;
        /*0150*/ PRMT R10, RZ, 0x5410, R4.reuse ;
        /*0160*/ PRMT R11, RZ, 0x7610, R4 ;
        /*0170*/ PRMT R2, RZ, 0x5410, R8 ;
        /*0180*/ PRMT R13, RZ, 0x5410, R9 ;
        /*0190*/ PRMT R4, RZ, 0x5410, R5 ;
        /*01a0*/ PRMT R19, RZ, 0x5410, R6 ;
        /*01b0*/ PRMT R8, RZ, 0x7610, R8 ;
        /*01c0*/ PRMT R9, RZ, 0x7610, R9 ;
        /*01d0*/ PRMT R5, RZ, 0x7610, R5 ;
        /*01e0*/ PRMT R6, RZ, 0x7610, R6 ;
        /*01f0*/ PRMT R20, RZ, 0x5410, R7 ;
        /*0200*/ FMNMX3 R21, |R2|, |R8|, |R13|, !PT ;
        /*0210*/ FMNMX3 R22, |R9|, |R16|, |R15|, !PT ;
        /*0220*/ FMNMX3 R23, |R17|, |R18|, |R10|, !PT ;
        /*0230*/ FMNMX3 R24, |R11|, |R4|, |R5|, !PT ;
        /*0240*/ FMNMX3 R25, |R19|, |R6|, |R20|, !PT ;
        /*0250*/ PRMT R7, RZ, 0x7610, R7 ;
        /*0260*/ FMNMX3 R21, R21, R22, R23, !PT ;
        /*0270*/ FMNMX3 R24, R24, R25, |R7|, !PT ;
        /*0280*/ FMNMX R21, R21, R24, !PT ;
        /*02a0*/ FMUL R21, R21, 0.16666667163372039795 ;
        /*02d0*/ FMUL R21, R14, R21 ;
        /*0300*/ F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R21, RZ, R21, RZ ;
        /*0320*/ LOP3.LUT R21, R21, 0xffff, RZ, 0xc0, !PT ;
        /*0330*/ F2FP.F16.E4M3.UNPACK_B R22, R21 ;
        /*0340*/ HADD2.F32 R23, -RZ, R22.H0_H0 ;
        /*0350*/ IMAD.MOV.U32 R22, RZ, RZ, RZ ;
        /*0360*/ FSETP.NEU.AND P0, PT, R23, RZ, PT ;
        /*0370*/ @P0 MUFU.RCP R14, R14 ;
        /*0380*/ @P0 FMUL R23, R23, R14 ;
        /*03b0*/ @P0 MUFU.RCP R22, R23 ;
        /*03e0*/ FMUL R20, R20, R22.reuse ;
        /*03f0*/ FMUL R7, R7, R22.reuse ;
        /*0400*/ FMUL R17, R17, R22.reuse ;
        /*0410*/ FMUL R18, R18, R22.reuse ;
        /*0420*/ FMUL R19, R19, R22.reuse ;
        /*0430*/ FMUL R6, R6, R22 ;
        /*0440*/ F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C R7, R7, R20, RZ ;
        /*0450*/ FMUL R16, R16, R22.reuse ;
        /*0460*/ FMUL R15, R15, R22.reuse ;
        /*0470*/ F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C R17, R18, R17, RZ ;
        /*0480*/ FMUL R13, R13, R22.reuse ;
        /*0490*/ F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C R19, R6, R19, R7 ;
        /*04a0*/ FMUL R6, R2, R22.reuse ;
        /*04b0*/ FMUL R2, R9, R22.reuse ;
        /*04c0*/ FMUL R4, R4, R22.reuse ;
        /*04d0*/ FMUL R7, R5, R22 ;
        /*04e0*/ F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C R15, R15, R16, R17 ;
        /*04f0*/ FMUL R5, R8, R22.reuse ;
        /*0500*/ FMUL R10, R10, R22.reuse ;
        /*0510*/ FMUL R11, R11, R22 ;
        /*0520*/ F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C R13, R2, R13, R15 ;
        /*0530*/ F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C R7, R7, R4, R19 ;
        /*0560*/ F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C R6, R5, R6, R13 ;
        /*0570*/ F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C R7, R11, R10, R7 ;
        /*05a0*/ STG.E.64 desc[UR4][R4.64], R6 ;
        /*05b0*/ STG.E.U8 desc[UR4][R2.64], R21 ;
        /*05c0*/ EXIT ;
        """)
    facts = sass_wiring_facts(good.splitlines())
    assert facts is not None and all(facts.values()), facts
    assert sass_wiring_facts(["/*0000*/ EXIT ;"]) is None
    mutants = (
        ("code_order", "PACK_AB_MERGE_C R6, R5, R6, R13", "PACK_AB_MERGE_C R6, R6, R5, R13"),
        ("code_order", "STG.E.64 desc[UR4][R4.64], R6", "STG.E.64 desc[UR4][R4.64], R7"),
        ("guarded_reciprocals", "@P0 MUFU.RCP R14, R14", "@P0 MUFU.RCP R14, R23"),
        ("guarded_reciprocals", "@P0 MUFU.RCP R14, R14", "MUFU.RCP R14, R14"),
        ("guarded_reciprocals", "@P0 FMUL R23, R23, R14", "FMUL R23, R23, R14"),
        ("scale_convert", "PACK_AB_MERGE_C R21, RZ, R21, RZ", "PACK_AB_MERGE_C R21, R21, RZ, RZ"),
        ("scale_product", "FMUL R21, R21, 0.16666667163372039795", "FMUL R14, R14, 0.16666667163372039795"),
        ("scale_product", "0.16666667163372039795", "0.16666665673255920410"),
        ("zero_else", "IMAD.MOV.U32 R22, RZ, RZ, RZ", "IMAD.MOV.U32 R22, RZ, RZ, 0x80000000"),
        ("no_ftz_multiply", "FMUL R21, R14, R21", "FMUL.FTZ R21, R14, R21"),
    )
    for fact, old, new in mutants:
        assert good.count(old) == 1
        got = sass_wiring_facts(good.replace(old, new).splitlines())
        assert got is not None and not got[fact], f"the change {old!r} -> {new!r} leaves {fact} true: {got}"
    for other_zero in ("HFMA2 R22, -RZ, RZ, 0, 0",):  # another assembler's zero move is the same fact
        got = sass_wiring_facts(good.replace("IMAD.MOV.U32 R22, RZ, RZ, RZ", other_zero).splitlines())
        assert got is not None and all(got.values()), got
    # the stored words may reach the store's register pair through register copies (the wide rendering's code does): the same
    # facts, and the two copies exchanged are the two words exchanged
    store = "/*05a0*/ STG.E.64 desc[UR4][R4.64], R6 ;"
    copies = "/*0580*/ IMAD.MOV.U32 R26, RZ, RZ, {} ;\n/*0590*/ IMAD.MOV.U32 R27, RZ, RZ, {} ;\n/*05a0*/ STG.E.64 desc[UR4][R4.64], R26 ;"
    assert good.count(store) == 1
    got = sass_wiring_facts(good.replace(store, copies.format("R6", "R7")).splitlines())
    assert got is not None and all(got.values()), got
    got = sass_wiring_facts(good.replace(store, copies.format("R7", "R6")).splitlines())
    assert got is not None and not got["code_order"], got


@pytest.mark.parametrize("width", WIDTHS, ids=wid)
def test_entry_binding_compiles_the_pinned_rendering(width, tmp_path):
    """The launch arguments the ENTRY builds from CUDA tensors -- of 1 row and of 8192 rows -- compile to the PTX text of the
    fake-tensor rendering pinned above, byte for byte, the kernel symbol and its parameter block included, at each served width:
    the kernel the entry ships is the pinned one whatever row count it is compiled at (no extent of an operand enters it).
    Compile-only, for ``sm_100a`` (a target both compiler flavours assemble): any CUDA device serves; nothing is launched."""
    if not torch.cuda.is_available():
        pytest.skip("a CUDA device is required to build the entry's launch arguments (any compute capability: the cell compiles, never launches)")
    msg = entry._dsl_error((10, 0))
    if msg is not None:
        pytest.skip(msg)
    arm = (True, None)
    texts = []
    # one fresh process per rendering: inside one process the DSL serves the second binding from its own compile cache and keeps no file
    specs = (("fake", _spec(arm, width=width)), ("rows1", _spec(arm, "bind", 1, width)), (f"rows{kcfg.MAX_ROWS}", _spec(arm, "bind", kcfg.MAX_ROWS, width)))
    for tag, spec in specs:
        sub = tmp_path / tag
        sub.mkdir()
        _, kept, rejected = _render(sub, "sm_100a", [spec])
        assert not rejected, rejected
        ptx_files = [f for f in kept.get(spec, []) if f.endswith(".ptx")]
        assert len(ptx_files) == 1, f"{spec}: expected one PTX, kept {kept.get(spec)}"
        texts.append(Path(ptx_files[0]).read_text())
    entry_line = lambda text: next(ln for ln in text.splitlines() if ".entry" in ln)  # noqa: E731
    for text, rows in zip(texts[1:], (1, kcfg.MAX_ROWS)):
        assert text == texts[0], (
            f"the entry's launch arguments ({rows} rows) compile to another kernel than the pinned rendering:\n"
            f"  pinned: {entry_line(texts[0])}\n  entry:  {entry_line(text)}"
        )


# ---------------------------------------------------------------------------------------------------------------------------
# device
# ---------------------------------------------------------------------------------------------------------------------------
_ENTRIES = {}


def _entry(dev, arm=(None, None), width=WIDTH):
    """One entry per (device, launch arm, width) for the cells that only launch (an entry is one compiled kernel for every row
    count)."""
    key = (str(dev), arm, width)
    if key not in _ENTRIES:
        _ENTRIES[key] = make_entry(dev, arm, width)
    return _ENTRIES[key]


def _snap(k, x, scale, **outs):
    """One call; ``{codes, scales}`` as CLONES taken behind a synchronize."""
    codes, scales = k(x, scale, **outs)
    torch.cuda.synchronize()
    return dict(codes=codes.clone(), scales=scales.clone())


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a.view(U8), b.view(U8)))


def _assert_same(got, want, label, names=("codes", "scales")):
    for name in names:
        differing = int((got[name].view(U8) != want[name].view(U8)).sum()) if got[name].shape == want[name].shape else -1
        assert _same(got[name], want[name]), f"{label}: {name} differs in {differing} of {got[name].numel()} bytes"


def _outs(rows, dev, extra=0, codes_fill=0xA5, scales_fill=0, width=WIDTH):
    """Fresh caller-owned outputs of ``rows`` rows (``extra`` more code rows and, with them, one more scale band)."""
    return dict(
        codes=torch.full((rows + extra, width // 2), codes_fill, dtype=U8, device=dev),
        scales=torch.full((scale_rows(rows) + (128 if extra else 0), width // BLOCK), scales_fill, dtype=U8, device=dev).view(E4M3),
    )


@pytest.mark.parametrize("bits", SCALE_BITS, ids=[scale_id(b) for b in SCALE_BITS])
def test_matches_the_reference(bits):
    """The entry's bytes against the reference written from the format's definition, per global scale, at 1, 2, 3, 6, 8, 64, 129 and
    1024 rows of random and structured operands, in the wait + release arm: every block scale BITWISE, read through the layout
    written out in the test helpers; every code inside the two-code bracket of the approximate reciprocals; the padded rows of the
    entry-owned scale buffer zero.  The count of elements whose bracket holds two codes is one line of the run's "measured" section."""
    dev = _device_or_skip()
    import frost_routing

    k = _entry(dev, (True, None))
    scale = scale_tensor(bits, dev)
    two, elements = 0, 0
    for rows in ROWS:
        x = make_operands(rows, dev, seed=11 + rows, kind="structured" if rows in (3, 129) else "random")
        got = _snap(k, x, scale)
        assert tuple(got["codes"].shape) == (rows, WIDTH // 2) and tuple(got["scales"].shape) == (scale_rows(rows), BLOCKS)
        two += assert_reference(got["codes"], got["scales"], x, scale, label=f"{scale_id(bits)} rows {rows}")
        elements += rows * WIDTH
    frost_routing.measured(
        f"FP4 row quantization, reference cells under {scale_id(bits)}", f"{two} of {elements} elements have a two-code bracket; 0 outside it"
    )


@pytest.mark.parametrize("rows", (kcfg.MAX_ROWS, kcfg.MAX_ROWS - 1), ids=lambda rows: f"rows{rows}")
def test_matches_the_reference_at_the_row_ceiling(rows):
    """ONE call at the row ceiling and ONE call one row below it (8192 rows: 64 whole scale bands and the last served element
    index; 8191 rows: a padded row in the last band), structured operands, the wait + release arm, entry-owned outputs.  The call is
    held to the reference of ``test_matches_the_reference`` slab by slab of 1024 rows (the reference is row-wise; a slab's block
    scales are the whole bands that hold its rows): every block scale bitwise through the layout, every code inside the two-code
    bracket, the padded row of the last band zero.  Then the same operands 1024 rows per call: every code byte and every block
    scale of the one call is the byte of those calls, so the row count moved nothing."""
    dev = _device_or_skip()
    k = _entry(dev, (True, None))
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    x = make_operands(rows, dev, seed=13 + rows, kind="structured")
    assert k.launch_shape_for(rows).grid == (rows, 1, 1)
    whole = _snap(k, x, scale)
    assert tuple(whole["codes"].shape) == (rows, WIDTH // 2) and tuple(whole["scales"].shape) == (scale_rows(rows), BLOCKS)
    for begin in range(0, rows, WAVE_ROWS):
        end = min(rows, begin + WAVE_ROWS)
        bands = whole["scales"][begin : begin + scale_rows(end - begin)]
        assert_reference(whole["codes"][begin:end], bands, x[begin:end], scale, label=f"rows {begin} .. {end - 1} of ONE call of {rows} rows")
    pieces = [_snap(k, x[b : b + WAVE_ROWS], scale) for b in range(0, rows, WAVE_ROWS)]
    assert torch.equal(torch.cat([piece["codes"] for piece in pieces]), whole["codes"]), f"the codes of ONE call of {rows} rows against {len(pieces)} calls"
    chunked = torch.cat([scale_bytes_of_rows(piece["scales"], piece["codes"].shape[0]) for piece in pieces])
    assert torch.equal(chunked, scale_bytes_of_rows(whole["scales"], rows)), f"the block scales of ONE call of {rows} rows against {len(pieces)} calls"
    assert len(k.compiled) == 1, "the compiled kernel of every other row count served the ceiling"


@pytest.mark.parametrize("rows", WIDE_ROWS, ids=lambda rows: f"rows{rows}")
def test_wide_rows_match_the_reference(rows):
    """Width 17408 -- two thread blocks a row -- at 1, 64, 65, 128 and 8192 rows (a row alone, the producer's one-tile call and the
    first row behind it, one whole scale band, the row ceiling: 64 whole bands and the last served element index), structured
    operands, the wait + release arm, entry-owned outputs.  Under the non-power-of-two plain scale the call is held to the
    reference slab by slab of 512 rows: every block scale bitwise through the layout, every code inside the two-code bracket, the
    padded rows zero.  Under the power-of-two scale 0.25 the LAST rows of the call are the exact rows (every rounding tie in both
    signs under every power-of-two block scale, signed zeros, an underflowing and a saturating block): there every code is ONE
    code, pinned bitwise, in both thread blocks of the row and at the far end of the address range.  Then the same operands 512
    rows per call write the bytes of the one call: the row count moved nothing."""
    dev = _device_or_skip(WIDE_WIDTH)
    k = _entry(dev, (True, None), WIDE_WIDTH)
    assert k.launch_shape_for(rows) == ((rows, 2, 1), (WIDE_WIDTH // BLOCK // 2, 1, 1), 0)
    for bits in (ODD_SCALE_BITS, QUARTER_SCALE_BITS):
        scale = scale_tensor(bits, dev)
        x = make_operands(rows, "cpu", seed=17 + rows, kind="structured", width=WIDE_WIDTH)
        if bits == QUARTER_SCALE_BITS:
            exact = exact_operands(bits, WIDE_WIDTH)
            x[max(0, rows - exact.shape[0]) :] = exact[: min(rows, exact.shape[0])]
        x = x.to(dev)
        whole = _snap(k, x, scale)
        assert tuple(whole["codes"].shape) == (rows, WIDE_WIDTH // 2) and tuple(whole["scales"].shape) == (scale_rows(rows), WIDE_BLOCKS)
        for begin in range(0, rows, WIDE_SLAB_ROWS):
            end = min(rows, begin + WIDE_SLAB_ROWS)
            bands = whole["scales"][begin : begin + scale_rows(end - begin)]
            label = f"width {WIDE_WIDTH} {scale_id(bits)} rows {begin} .. {end - 1} of ONE call of {rows} rows"
            assert_reference(whole["codes"][begin:end], bands, x[begin:end], scale, label=label)
        if rows > WIDE_SLAB_ROWS:
            pieces = [_snap(k, x[b : b + WIDE_SLAB_ROWS], scale) for b in range(0, rows, WIDE_SLAB_ROWS)]
            assert torch.equal(
                torch.cat([piece["codes"] for piece in pieces]), whole["codes"]
            ), f"the codes of ONE call of {rows} rows against {len(pieces)} calls"
            chunked = torch.cat([scale_bytes_of_rows(piece["scales"], piece["codes"].shape[0], WIDE_WIDTH) for piece in pieces])
            assert torch.equal(chunked, scale_bytes_of_rows(whole["scales"], rows, WIDE_WIDTH)), f"the block scales of ONE call of {rows} rows"
    assert len(k.compiled) == 1, "one compiled kernel served every row count of the width"


def test_wide_row_writes_each_half_from_its_own_thread_block():
    """The seam of a 17408-wide row: block 543 is the last block of the row's first thread block, block 544 the first of its
    second.  Three rows whose every block holds its own index as a value (block ``b`` of row ``r``: the maximum ``6 x 2^(r % 3)``
    at position ``b % 16``, and ``(b % 7 + 1) / 2`` in the other positions -- so two neighbouring blocks differ in their codes),
    under the scale 0.25: every code and every block scale is pinned bitwise by the reference, and a block's eight code bytes
    and its scale byte are the bytes of the same sixteen values in ANY other block of the row -- the row moved by 544 blocks
    (its halves exchanged) writes the first call's bytes moved by 544 blocks.  A second thread block that addressed the first
    one's blocks leaves the upper half of every row at the sentinel."""
    dev = _device_or_skip(WIDE_WIDTH)
    half = WIDE_BLOCKS // 2
    rows = 3
    b = torch.arange(WIDE_BLOCKS)
    x = ((b % 7 + 1).float() / 2).reshape(1, WIDE_BLOCKS, 1).repeat(rows, 1, BLOCK)
    for r in range(rows):
        x[r, b, b % BLOCK] = 6.0 * 2.0 ** (r % 3)
    x = x.reshape(rows, WIDE_WIDTH).bfloat16()
    moved = x.reshape(rows, 2, half * BLOCK).flip(1).reshape(rows, WIDE_WIDTH).contiguous()
    scale = scale_tensor(QUARTER_SCALE_BITS, dev)
    for arm in LAUNCH_ARMS:
        k = _entry(dev, arm, WIDE_WIDTH)
        got = _snap(k, x.to(dev), scale, **_outs(rows, dev, width=WIDE_WIDTH))
        assert_reference(got["codes"], got["scales"], x, scale, label="the seam rows")
        stored = scale_bytes_of_rows(got["scales"], rows, WIDE_WIDTH)
        assert bool(exact_blocks(stored, scale).all()), "every block of the seam rows is exact: one code per element"
        codes = got["codes"].cpu().reshape(rows, WIDE_BLOCKS, BLOCK // 2)
        assert not bool((codes == 0xA5).all(dim=2).any()), "a block of the row kept the sentinel"
        assert not torch.equal(codes[:, half - 1], codes[:, half]) and not torch.equal(codes[:, 0], codes[:, half]), "the seam blocks hold their own values"
        other = _snap(k, moved.to(dev), scale, **_outs(rows, dev, width=WIDE_WIDTH))
        other_codes = other["codes"].cpu().reshape(rows, 2, half, BLOCK // 2).flip(1).reshape(rows, WIDE_BLOCKS, BLOCK // 2)
        assert torch.equal(other_codes, codes), "a block's codes follow its values across the seam"
        other_scales = scale_bytes_of_rows(other["scales"], rows, WIDE_WIDTH).reshape(rows, 2, half).flip(1).reshape(rows, WIDE_BLOCKS)
        assert torch.equal(other_scales, stored), "a block's scale follows its values across the seam"


def test_width_17408_declines_by_name_on_a_part_it_is_not_listed_for():
    """The device half of the width's accept / reject pair, on a cc 10.x part OUTSIDE the width's list (cc 10.3): the part serves
    width 5120 -- one launch, held to the reference -- and declines width 17408 by name in ``compile()``, ``compile(rows)`` and
    the first call, which launches nothing (the caller's outputs keep their sentinel).  On a listed part the pair's accept half
    is every 17408 cell of this module and its reject half has no device to run on: a skip that says so."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    dev = torch.device("cuda", torch.cuda.current_device())
    cc = torch.cuda.get_device_capability(dev)
    if not entry.cc_supported(cc):
        pytest.skip(f"the FP4 row quantization decode step serves cc 10.x; this device is {cc[0]}.{cc[1]}")
    text = entry.width_cc_error(WIDE_WIDTH, cc)
    if text is None:
        pytest.skip(f"cc {cc[0]}.{cc[1]} is on the list of width {WIDE_WIDTH}: the decline needs a cc 10.x part that is not (cc 10.3)")
    if entry._dsl_error(cc) is not None:
        pytest.skip(entry._dsl_error(cc))
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    x = make_operands(3, dev, seed=5)
    got = _snap(_entry(dev), x, scale)
    assert_reference(got["codes"], got["scales"], x, scale, label="width 5120 on a part that declines width 17408")
    k = make_entry(dev, width=WIDE_WIDTH)
    for rows in (None, 3):
        with pytest.raises(NotImplementedError, match=re.escape(text) + "$"):
            k.compile(rows)
    wide = make_operands(3, dev, seed=6, width=WIDE_WIDTH)
    sentinel = _outs(3, dev, codes_fill=0x77, scales_fill=0x77, width=WIDE_WIDTH)
    with pytest.raises(NotImplementedError, match=re.escape(text) + "$"):
        k(wide, scale, **sentinel)
    torch.cuda.synchronize()
    assert bool((sentinel["codes"] == 0x77).all()) and bool((sentinel["scales"].view(U8) == 0x77).all()), "a declined call launches nothing"
    assert not k.compiled and not k.buffers, "a declined compile builds and allocates nothing"


@pytest.mark.parametrize("bits", SCALE_BITS, ids=[scale_id(b) for b in SCALE_BITS])
def test_scale_byte_of_every_block_maximum(bits):
    """EVERY finite bf16 magnitude as the maximum of one block (32,640 blocks, one call of 102 rows), per global scale: the stored
    scale byte equals the definition's ``e4m3(gs x (amax x fp32(1/6)))`` for every one of them -- a proof per global scale, not a
    sample -- and every code is inside the bracket.  Under the three constructed scales this cell FAILS for a kernel that forms the
    product in another association (``test_reference_separates_the_scale_associations`` pins on how many blocks)."""
    dev = _device_or_skip()
    x = all_maxima_operand()
    scale = scale_tensor(bits, dev)
    got = _snap(_entry(dev, (True, None)), x.to(dev), scale)
    stored = scale_bytes_of_rows(got["scales"], x.shape[0]).reshape(-1)
    want = maxima_scale_bytes(bits)
    differing = (stored != want).nonzero().reshape(-1)
    assert not differing.numel(), (
        f"{scale_id(bits)}: {differing.numel()} of {want.numel()} block maxima get another scale byte than the definition "
        f"(first: bf16 pattern {int(differing[0]):#06x}, stored {int(stored[differing[0]]):#04x}, definition {int(want[differing[0]]):#04x})"
    )
    assert_reference(got["codes"], got["scales"], x, scale, label=f"{scale_id(bits)} every block maximum")


@pytest.mark.parametrize("width", WIDTHS, ids=wid)
@pytest.mark.parametrize("bits", POWER_OF_TWO_SCALE_BITS, ids=[scale_id(b) for b in POWER_OF_TWO_SCALE_BITS])
def test_exact_cells(bits, width):
    """Power-of-two global scales and block scales: both reciprocals are exact, so EVERY code is pinned BITWISE.  Row by row
    (``exact_operands``): every E2M1 rounding tie (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5 times the step, both signs) goes to the even
    code, under every power-of-two block scale E4M3 holds and with the block maximum at each of the sixteen positions; zeros of both
    signs encode as 0 and 8 under scale byte 0; a block whose scale underflows to the zero code encodes as zeros with the signs
    kept; a block of the largest finite bf16 magnitude saturates its scale at ``0x7E`` and its large elements at +-6; bf16
    subnormals have scale byte 0.  At width 17408 the tie row spans both thread blocks of its row."""
    dev = _device_or_skip(width)
    x = exact_operands(bits, width)
    scale = scale_tensor(bits, dev)
    for arm in LAUNCH_ARMS:
        got = _snap(_entry(dev, arm, width), x.to(dev), scale)
        assert_reference(got["codes"], got["scales"], x, scale, label=f"exact {scale_id(bits)} width {width}")
        stored = scale_bytes_of_rows(got["scales"], x.shape[0], width)
        codes = unpack_e2m1(got["codes"].cpu())
        want = exact_codes(x, stored, scale)
        rows = [r for name, r in EXACT_ROWS.items() if name != "saturating"]
        bad = codes[rows] != want[rows]
        assert not bool(
            bad.any()
        ), f"exact {scale_id(bits)}: {int(bad.sum())} codes differ from e2m1(x x gs / F) (first at {tuple(int(v) for v in bad.nonzero()[0])})"
        ties = stored[EXACT_ROWS["ties"]]
        assert set(ties.tolist()) == {int(v) for v in torch.exp2(torch.arange(-9.0, 9.0)).to(E4M3).view(U8)}, "every power-of-two block scale"
        tie_row = x[EXACT_ROWS["ties"]].float().reshape(width // BLOCK, BLOCK)
        assert set(tie_row.abs().argmax(dim=1).tolist()) == set(range(BLOCK)), "the block maximum sits at each of the sixteen positions"
        assert bool((stored[EXACT_ROWS["zeros"]] == 0).all()) and set(codes[EXACT_ROWS["zeros"]].tolist()) == {0, 8}
        assert bool((stored[EXACT_ROWS["underflow"]] == 0).all()) and set(codes[EXACT_ROWS["underflow"]].tolist()) == {0, 8}
        assert bool((stored[EXACT_ROWS["subnormal"]] == 0).all()) and set(codes[EXACT_ROWS["subnormal"]].tolist()) == {0, 8}
        sat = EXACT_ROWS["saturating"]
        assert bool((stored[sat] == 0x7E).all()), "the scale saturates at 448"
        assert codes[sat].reshape(-1, 4).unique(dim=0).tolist() == [[7, 15, 0, 8]], "the large elements saturate at +-6, the zeros keep their sign"


@pytest.mark.parametrize("rows", (1, 8, 129))
def test_codes_equal_the_norm_entrys_nvfp4_form(rows):
    """Two kernels of one convention inside the repository: ``cudnn.AddNormQuantDecode(add=False, bf16=True, quant="nvfp4")``
    returns the normalized bf16 rows, their codes and their block scales in one launch; this entry on those bf16 rows with the same
    global scale returns the SAME codes and the SAME scale buffer, raw bytes."""
    dev = _device_or_skip()
    norm = cudnn.AddNormQuantDecode(dev, WIDTH, 1e-6, add=False, bf16=True, quant="nvfp4")
    gen = torch.Generator(device="cpu").manual_seed(300 + rows)
    x = (torch.randn(rows, WIDTH, generator=gen) * 3).bfloat16().to(dev)
    weight = (torch.randn(WIDTH, generator=gen) * 0.3).bfloat16().to(dev)
    for bits in (ODD_SCALE_BITS, 0x42140000, CONSTRUCTED_SCALE_BITS[0]):
        scale = scale_tensor(bits, dev)
        out, codes, scales = norm(x, None, weight, scale)
        torch.cuda.synchronize()
        assert bool(torch.isfinite(out.float()).all())
        want = dict(codes=codes.clone(), scales=scales.clone())
        got = _snap(_entry(dev), out.clone(), scale)
        _assert_same(got, want, f"rows {rows} {scale_id(bits)}: this entry on the norm entry's bf16 rows")


def test_codes_equal_the_gate_up_entrys_bytes_on_exact_ties():
    """Two kernels of one convention at width 17408: ``cudnn.SwigluFp4Decode`` at ``Geometry(5120, 17408)`` quantizes its bf16
    values ``v`` in the launch that forms them; this entry quantizes the same ``v`` under the same global scale.  64 rows of the
    exact case (``gate_up_tie_case``: gates 0 or at least 32, every product a bf16 value, ``v`` known on the host): in every block
    seven channels sit EXACTLY ON a midpoint of the code grid, in both signs, and two are signed zeros.  The codes and the scale
    buffer of the two kernels are the SAME bytes -- a tie is where two encoders of one bracket could part -- and both are the
    reference's one code per element (the even code on a tie)."""
    dev = _device_or_skip(WIDE_WIDTH)
    from cudnn.gemm.frost.swiglu_decode import swiglu_fp4_decode as gate_up

    msg = gate_up.dsl_error(torch.cuda.get_device_capability(dev))
    if msg is not None:
        pytest.skip(msg)
    rows = 64
    case = gate_up_tie_case(rows)
    scale = scale_tensor(GATE_UP_SCALE_BITS, dev)
    producer = cudnn.SwigluFp4Decode(dev, cudnn.gemm.SwigluGeometry(GATE_UP_HIDDEN, WIDE_WIDTH))
    weight, weight_scale = gate_up.interleave_gate_up(case["weight"].to(dev), atoms_of(case["weight_scale"]).to(dev))
    produced = _outs(rows, dev, width=WIDE_WIDTH)
    producer(
        weight,
        weight_scale,
        case["activation"].to(dev),
        atoms_of(case["activation_scale"]).to(dev),
        scale_tensor(0x3F800000, dev),
        scale,
        produced["codes"],
        produced["scales"].reshape(-1),
    )
    torch.cuda.synchronize()
    want = dict(codes=produced["codes"].clone(), scales=produced["scales"].clone())
    v = case["v"]
    for arm in LAUNCH_ARMS:
        got = _snap(_entry(dev, arm, WIDE_WIDTH), v.to(dev), scale, **_outs(rows, dev, width=WIDE_WIDTH))
        _assert_same(got, want, f"this entry on the gate / up entry's bf16 values ({rows} rows, width {WIDE_WIDTH})")
        assert_reference(got["codes"], got["scales"], v, scale, label="the gate / up exact case")
        stored = scale_bytes_of_rows(got["scales"], rows, WIDE_WIDTH)
        assert bool(exact_blocks(stored, scale).all()), "every block of the case is exact: one code per element"
        codes = unpack_e2m1(got["codes"].cpu())
        assert torch.equal(codes, exact_codes(v, stored, scale)), "the codes of the exact case"
        assert set((codes[:, case["ties"]] & 7).unique().tolist()) == {0, 2, 4, 6}, "a tie rounds to the even code"


def test_nan_and_infinity_blocks_touch_only_their_block():
    """A block that holds a NaN or an infinity is outside the contract: that block's codes and scale are unspecified.  EVERY other
    block of the row and every other row writes the bytes of a run without them.  What the affected blocks hold is one line of the
    run's "measured" section, never an assertion."""
    dev = _device_or_skip()
    import frost_routing

    rows = 4
    clean = make_operands(rows, "cpu", seed=77)
    dirty = clean.clone()
    marks = {(0, 319): float("nan"), (1, 7): float("nan"), (2, 100): float("inf"), (3, 0): -float("inf")}
    dirty[0, 319 * BLOCK : 320 * BLOCK] = float("nan")  # a block of NaN only
    dirty[1, 7 * BLOCK + 3] = float("nan")
    dirty[2, 100 * BLOCK + 15] = float("inf")
    dirty[3, 0] = -float("inf")
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    k = _entry(dev)
    want = _snap(k, clean.to(dev), scale)
    got = _snap(k, dirty.to(dev), scale)
    affected = torch.zeros(rows, BLOCKS, dtype=torch.bool)
    for row, block in marks:
        affected[row, block] = True
    code_blocks = lambda t: t["codes"].cpu().reshape(rows, BLOCKS, BLOCK // 2)  # noqa: E731
    assert torch.equal(code_blocks(got)[~affected], code_blocks(want)[~affected]), "a block without a NaN or an infinity changed its codes"
    got_scales, want_scales = scale_bytes_of_rows(got["scales"], rows), scale_bytes_of_rows(want["scales"], rows)
    assert torch.equal(got_scales[~affected], want_scales[~affected]), "a block without a NaN or an infinity changed its scale"
    seen = "; ".join(
        f"({row}, {block}) {'NaN' if value != value else value}: scale {int(got_scales[row, block]):#04x}, codes {code_blocks(got)[row, block].tolist()}"
        for (row, block), value in marks.items()
    )
    frost_routing.measured("FP4 row quantization, blocks with a NaN or an infinity (unspecified by contract; reported, not asserted)", seen)


def test_output_ownership_per_output():
    """Per output: a passed output is returned AS GIVEN and written in its live rows only (the code rows past ``rows`` and every
    scale byte that is not a live row's keep a sentinel); an output that is not passed is the entry's buffer of the row count, the
    same object on the next call, its scale buffer zero in the padded rows; both ownerships write the same bytes, in every mix."""
    dev = _device_or_skip()
    k = make_entry(dev, (True, None))
    for rows in (1, 3, 129):
        x = make_operands(rows, dev, seed=40 + rows)
        scale = scale_tensor(ODD_SCALE_BITS, dev)
        codes, scales = k(x, scale)
        torch.cuda.synchronize()
        assert codes is k.outputs(rows)["codes"] and scales is k.outputs(rows)["scales"]
        assert tuple(codes.shape) == (rows, WIDTH // 2) and tuple(scales.shape) == (scale_rows(rows), BLOCKS) and scales.dtype == E4M3
        owned = dict(codes=codes.clone(), scales=scales.clone())
        assert_reference(owned["codes"], owned["scales"], x, scale, label=f"entry-owned rows {rows}")
        mine = _outs(rows, dev, extra=3, codes_fill=0xA5, scales_fill=0x55)
        got_codes, got_scales = k(x, scale, **mine)
        torch.cuda.synchronize()
        assert got_codes is mine["codes"] and got_scales is mine["scales"]
        assert _same(mine["codes"][:rows], owned["codes"]) and bool((mine["codes"][rows:] == 0xA5).all()), f"rows {rows}: caller-owned codes"
        flat = mine["scales"].view(U8).cpu().reshape(-1)
        live = scale_layout_mask(mine["scales"].shape[0], rows)
        assert torch.equal(flat[live], owned["scales"].view(U8).cpu().reshape(-1)[scale_layout_mask(scale_rows(rows), rows)]), f"rows {rows}: live scale bytes"
        assert bool((flat[~live] == 0x55).all()), f"rows {rows}: the kernel wrote a scale byte that is not a live row's"
        for passed in ("codes", "scales"):
            fresh = _outs(rows, dev)
            pair = k(x, scale, **{passed: fresh[passed]})
            torch.cuda.synchronize()
            assert pair[("codes", "scales").index(passed)] is fresh[passed]
            _assert_same(dict(codes=pair[0], scales=pair[1]), owned, f"rows {rows}: only {passed} passed")
        again = k(x, scale)
        assert again[0] is codes and again[1] is scales, "the entry-owned buffers of a row count are one pair"


@pytest.mark.parametrize("rows", (1, 17, 160, 1024))
def test_bit_neutral_arms_write_the_default_bytes(rows):
    """The launch arms (wait; wait + release) against the plain launch: identical bytes.  The arms run behind a torch copy on the
    same stream that rewrites ``x`` right before the launch; such a copy never releases its dependents, so the kernel starts only
    after it has completed -- this cell shows that an arm's bytes are the plain launch's, and nothing about WHERE the wait sits (the
    rendering cell pins that in the kernel's text, a later cell on the device)."""
    dev = _device_or_skip()
    xs = make_operands(rows, dev, seed=51 + rows, kind="structured")
    stale = make_operands(rows, dev, seed=52 + rows)
    for bits in (ODD_SCALE_BITS, CONSTRUCTED_SCALE_BITS[1]):
        scale = scale_tensor(bits, dev)
        base = _snap(_entry(dev), xs, scale)
        for arm, arm_id in zip(LAUNCH_ARMS[1:], LAUNCH_ARM_IDS[1:]):
            k = _entry(dev, arm)
            x = stale.clone()
            k(x, scale)  # warm (compile outside the compared sequence), on the stale values
            x.copy_(xs)  # a stream predecessor that writes the operand: an ordinary copy, complete before this launch starts
            _assert_same(_snap(k, x, scale), base, f"{arm_id} rows {rows} {scale_id(bits)}")


def test_release_overlaps_a_dependent_without_changing_bytes():
    """The release with a dependent on the stream: the step built with ``pdl=True`` (wait + release) followed by launches that carry
    the programmatic-stream-serialization attribute, wait, and copy the step's ``codes`` and ``scales``
    (``pdl_dependent_copy.DependentCopy``).  The dependent may start while the step runs; its wait holds its reads.  Eager and
    captured in a CUDA graph, at 1 and 32 rows: the copied bytes are those of the plain step."""
    dev = _device_or_skip()
    from pdl_dependent_copy import DependentCopy

    copy = DependentCopy(dev)
    k = make_entry(dev, (True, None))
    assert k.cfg.PDL and k.cfg.PDL_RELEASE
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    for rows in (1, 32):
        x = make_operands(rows, dev, seed=61 + rows)
        want = _snap(_entry(dev), x, scale)
        k.compile(rows)
        copies = dict(codes=torch.zeros(rows, WIDTH // 2, dtype=U8, device=dev), scales=torch.zeros(scale_rows(rows), BLOCKS, dtype=E4M3, device=dev))

        def chain():
            codes, scales = k(x, scale)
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
                for t in copies.values():
                    t.view(U8).fill_(0x33)
                graph.replay()
                torch.cuda.synchronize()
                _assert_same(copies, want, f"captured chain rows {rows}")
        finally:
            graph.reset()  # a test-owned graph is reset before the cell ends, also when it fails


def test_wait_holds_every_read_behind_a_predecessor_that_released_early():
    """The POSITION of the dependent-launch wait, on a device.  The stream predecessor is a launch that releases its dependents as
    its FIRST statement and only then writes ``x`` (``pdl_dependent_copy.EarlyReleaseWriter``: one thread block walks 1024 rows in
    many passes, of which only the last leaves the written values).  The step's kernel therefore STARTS while ``x`` holds other
    bytes, and its wait is the only thing that holds its reads of the row.

    The positive control comes first: a dependent WITHOUT a wait copies the buffer's last row behind the same writer and must read
    other bytes than the written ones, launched eagerly and replayed from a CUDA graph.  Only behind that observation does a pass
    of the step show anything; where the early start does not reproduce at all, the cell SKIPS (a coverage gap, not a pass), and
    either outcome is one line of the run's "measured" section.

    Then the step, in the wait and the wait + release arm, eager and captured: codes and scales are bitwise those of the plain step
    on the written values.  A kernel that read the row in front of its wait fails here in every row of its first scheduling wave.
    The eager launches are WARM ones: the first launch of a freshly compiled kernel returns to the host only when the work in
    flight on the stream has completed, so it never starts early and would show nothing."""
    dev = _device_or_skip()
    import frost_routing
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    rows = WAVE_ROWS
    new = make_operands(rows, dev, seed=67)
    stale = make_operands(rows, dev, seed=68)
    x = stale.clone()
    writer, unwaited = EarlyReleaseWriter(dev), DependentCopy(dev, wait=False)
    seen = torch.zeros(WIDTH, dtype=BF16, device=dev)

    def control():
        writer(new, x)
        unwaited(x[-1], seen)  # no wait: it reads whatever the last row holds when it starts

    def early_starts(run):
        """How many of four runs of the control read other bytes than the written ones (the dependent started in front of the write)."""
        count = 0
        for _ in range(4):
            x.copy_(stale)
            seen.view(torch.int16).fill_(0)
            torch.cuda.synchronize()  # an idle stream: the writer is the dependent's only predecessor in flight
            run()
            torch.cuda.synchronize()
            assert torch.equal(x.view(torch.int16), new.view(torch.int16)), "the writer leaves the written bytes"
            count += int(not torch.equal(seen.view(torch.int16), new[-1].view(torch.int16)))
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
    key = "FP4 row quantization decode step, the wait behind an early-releasing predecessor"
    seen_text = f"the control (a dependent without a wait) read other bytes than the written ones in {eager} of 4 eager launches and {captured} of 4 replays"
    if eager + captured == 0:
        frost_routing.measured(key, f"NOT COMPARED: {seen_text} -- the early start did not reproduce on this device")
        pytest.skip(f"{seen_text}: the early start did not reproduce on this device (a coverage gap, not a pass)")
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    want = _snap(_entry(dev), new, scale)
    compared, differing = 0, []
    for arm, arm_id in zip(LAUNCH_ARMS[1:], LAUNCH_ARM_IDS[1:]):
        k = _entry(dev, arm)
        k.compile(rows)
        outs = _outs(rows, dev)

        def chain():
            writer(new, x)  # releases at its entry, then writes x
            k(x, scale, **outs)  # may start at once; every read of x is behind its wait

        def restore():
            x.copy_(stale)
            outs["codes"].fill_(0xA5)
            outs["scales"].view(U8).fill_(0)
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


def test_one_compile_serves_every_row_count(monkeypatch):
    """Compiled once without an operand, the entry launches every row count -- entry-owned and caller-owned outputs, a 0-d and a
    ``[1]`` scale -- with compilation FORBIDDEN (the row count is a runtime argument, never a key)."""
    dev = _device_or_skip()
    k = make_entry(dev)
    k.compile()
    assert len(k.compiled) == 1 and set(k.buffers) == {1}
    import cutlass.cute as cute

    def forbidden(*args, **kwargs):
        raise AssertionError("a warm call compiled")

    monkeypatch.setattr(cute, "compile", forbidden)
    xs = make_operands(max(ROWS), dev, seed=71)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    for rows in ROWS:
        x = xs[:rows]
        got = _snap(k, x, scale)
        assert_reference(got["codes"], got["scales"], x, scale, label=f"rows {rows} after one compile")
        _assert_same(_snap(k, x, scale_tensor(ODD_SCALE_BITS, dev, zero_d=True)), got, f"rows {rows}: a 0-d scale")
        _assert_same(_snap(k, x, scale, **_outs(rows, dev)), got, f"rows {rows}: caller-owned outputs")
    k.compile(3)  # a second compile() is a no-op for the kernel
    assert len(k.compiled) == 1 and set(k.buffers) == set(ROWS)


def test_compile_declines_a_dsl_below_the_floor_before_the_kernel_is_built(monkeypatch):
    dev = _device_or_skip()
    from cudnn.frost import buffers

    k = make_entry(dev)
    x = make_operands(1, dev)
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.7.1")))
    with pytest.raises(NotImplementedError, match="requires nvidia-cutlass-dsl >= 4.8.0; found 4.7.1"):
        k.compile(1)
    with pytest.raises(NotImplementedError, match="found 4.7.1"):
        k(x, scale_tensor(ODD_SCALE_BITS, dev))
    assert not k.compiled


def test_graph_capture_replays_bitwise_with_eager():
    """Several launches captured into one CUDA graph after ``compile(rows)``: the replay is bitwise the eager run, and after the
    operands and the scales change IN PLACE the replay is bitwise a fresh eager run on the new values (every tensor is a launch
    argument: the graph holds pointers, never values)."""
    dev = _device_or_skip()
    rows = 6
    arms = ((True, None), (True, False), (True, None), (None, None))
    entries = [_entry(dev, arm) for arm in arms]
    for k in entries:
        k.compile(rows)
    xs = [make_operands(rows, dev, seed=100 + i, kind="structured" if i == 1 else "random") for i in range(len(arms))]
    scales = [scale_tensor(bits, dev) for bits in (ODD_SCALE_BITS, 0x3F800000, CONSTRUCTED_SCALE_BITS[0], 0x42140000)]
    outs = [_outs(rows, dev) for _ in arms]

    def eager():
        return [_snap(k, x, s) for k, x, s in zip(entries, xs, scales)]

    want = eager()
    graph = torch.cuda.CUDAGraph()

    def replay():
        for o in outs:
            o["codes"].fill_(0x55)
            o["scales"].view(U8).fill_(0)
        graph.replay()
        torch.cuda.synchronize()
        return outs

    try:
        with torch.cuda.graph(graph):
            for k, x, s, o in zip(entries, xs, scales, outs):
                k(x, s, **o)
        for _ in range(3):
            for got, ref in zip(replay(), want):
                _assert_same(got, ref, "graph replay bitwise with eager")
        for i, x in enumerate(xs):  # new values in the same storage
            x.copy_(make_operands(rows, dev, seed=500 + i))
            scales[i].copy_(scale_tensor((0x3E800000, CONSTRUCTED_SCALE_BITS[2], ODD_SCALE_BITS, 0x44800000)[i], dev))
        got_all = [{n: t.clone() for n, t in got.items()} for got in replay()]
        for got, ref in zip(got_all, eager()):
            _assert_same(got, ref, "the replay reads the operands' current values")
    finally:
        graph.reset()


def test_warm_call_allocates_nothing_and_never_synchronizes():
    """The warm path: with caller-owned outputs and with entry-owned outputs of a row count that was already called, three calls
    allocate no device memory, and a call under ``set_sync_debug_mode('error')`` raises nothing (no device read reaches the host;
    ``scale``'s value is never fetched)."""
    dev = _device_or_skip()
    rows = 8
    k = make_entry(dev, (True, None))
    x = make_operands(rows, dev, seed=81)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    mine = _outs(rows, dev)
    want = _snap(k, x, scale)
    k(x, scale, **mine)
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(3):
            k(x, scale, **mine)
            k(x, scale)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == allocated, "a warm call allocated device memory"
    _assert_same(mine, want, "the warm calls' bytes")


# The initialization of an entry-owned pair is stream work of the stream that allocated it (Rule 5).  The cells below park a stream
# behind a delay kernel, allocate a row count's pair on it (``compile(rows)`` / ``outputs(rows)``) and launch from ANOTHER stream
# while that work is still queued -- into the pair by default, into the pair passed back as explicit outputs (whole, one of the
# two, a view), into slices of another row count's pair.  Every cell first warms the entry with a real launch: a cold first launch
# synchronizes while the kernel's module loads, which hides the overlap.
DELAY = 1_000_000_000  # cycles of the delay kernel: about half a second on the validated part


def _park(stream, work=None, cycles=DELAY):
    """Park ``stream`` behind a delay kernel, run ``work()`` on it, and return an event recorded behind both: pending until the
    delay has run.  A cell queries it to PROVE that its call overlapped the parked work, and -- where the call must not wait on
    the host -- that it did not."""
    if not hasattr(torch.cuda, "_sleep"):
        pytest.skip("torch.cuda._sleep is unavailable")
    with torch.cuda.stream(stream):
        torch.cuda._sleep(cycles)
        if work is not None:
            work()
        marker = torch.cuda.Event()
        marker.record(stream)
    return marker


def _pooled(dev, rows, stream=None):
    """``stream`` (a fresh side stream when none is given) with blocks of the two output sizes of ``rows`` in its allocator pool,
    so the allocation inside ``compile(rows)`` on it is a pool hit and no allocation can synchronize the schedule away."""
    stream = torch.cuda.Stream(device=dev) if stream is None else stream
    with torch.cuda.stream(stream):
        blocks = _outs(rows, dev)
        del blocks
    torch.cuda.synchronize()
    return stream


def _taken_on_a_parked_stream(dev, k, rows):
    """``outputs(rows)`` taken by the caller on a side stream parked behind a delay: ``(pair, marker)``.  The pair's
    initialization is queued behind the delay; ``marker`` is pending until it has run."""
    pair = {}
    marker = _park(_pooled(dev, rows), lambda: pair.update(k.outputs(rows)))
    return pair, marker


def _warm_entry_and_reference(dev, arm, rows, seed):
    """A fresh entry warmed by a real one-row launch, operands of ``rows`` rows, and their bytes written into READY caller-owned
    outputs, held to the suite's reference: ``(entry, x, scale, want)``."""
    k = make_entry(dev, arm)
    x = make_operands(rows, dev, seed=seed)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    _snap(k, x[:1], scale)
    want = _snap(k, x, scale, **_outs(rows, dev))
    assert_reference(want["codes"], want["scales"], x, scale, label=f"rows {rows}: caller-owned outputs")
    return k, x, scale, want


@pytest.mark.usefixtures("settled_records")
@pytest.mark.parametrize("arm, arm_id", list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS)), ids=LAUNCH_ARM_IDS)
def test_warm_launch_waits_for_an_initialization_pending_on_another_stream(arm, arm_id):
    """``compile(rows)`` on a side stream behind a delay, the call on the original stream: the launch is ordered behind the
    pair's zero-fill although the host does not wait (the side stream's work is still pending when the call returns).  The codes
    AND every byte of the scale buffer are those of ready caller-owned outputs; without the ordering the kernel's block scales
    are written first and the delayed zero-fill erases every live scale byte."""
    dev = _device_or_skip()
    rows = 7
    k, x, scale, want = _warm_entry_and_reference(dev, arm, rows, seed=131)
    pending = _park(_pooled(dev, rows), lambda: k.compile(rows))
    codes, scales = k(x, scale)
    assert not pending.query(), "the call did not overlap the pending initialization (or it waited on the host)"
    torch.cuda.synchronize()
    assert codes is k.outputs(rows)["codes"] and scales is k.outputs(rows)["scales"]
    _assert_same(dict(codes=codes, scales=scales), want, f"{arm_id}: entry-owned outputs initialized on another stream")


@pytest.mark.usefixtures("settled_records")
def test_warm_launch_on_a_side_stream_waits_for_an_initialization_pending_on_the_original_stream():
    """The roles of the streams exchanged: ``compile(rows)`` on the original stream behind a delay, the call on a side stream."""
    dev = _device_or_skip()
    rows = 7
    k, x, scale, want = _warm_entry_and_reference(dev, (True, None), rows, seed=132)
    original = _pooled(dev, rows, torch.cuda.current_stream(dev))
    side = torch.cuda.Stream(device=dev)
    pending = _park(original, lambda: k.compile(rows))
    with torch.cuda.stream(side):
        codes, scales = k(x, scale)
    assert not pending.query(), "the call did not overlap the pending initialization (or it waited on the host)"
    torch.cuda.synchronize()
    _assert_same(dict(codes=codes, scales=scales), want, "entry-owned outputs initialized on the original stream, written on a side stream")


@pytest.mark.usefixtures("settled_records")
def test_captured_call_waits_on_the_host_for_a_pending_initialization_and_for_nothing_else():
    """The documented setup of a capture -- ``compile(rows)`` first -- on a side stream behind a delay, then a RAW capture
    (``torch.cuda.graph`` synchronizes the device when it is entered, which hides the schedule) and a replay at once.  A capturing
    stream cannot wait for an event recorded outside the capture, so the captured call waits for that ONE event on the host: the
    initialization is complete when the capture ends, unrelated work on a third stream is still pending (no stream or device
    synchronization), and both replays -- the second on new operand values -- write the bytes of ready caller-owned outputs."""
    dev = _device_or_skip()
    rows = 6
    k, x, scale, want = _warm_entry_and_reference(dev, (True, None), rows, seed=133)
    side = _pooled(dev, rows)
    unrelated = _park(torch.cuda.Stream(device=dev), cycles=4 * DELAY)
    pending = _park(side, lambda: k.compile(rows))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=dev)):
            graph.capture_begin()
            try:
                codes, scales = k(x, scale)
            finally:
                graph.capture_end()
        left_pending, synchronized_more = not pending.query(), unrelated.query()
        graph.replay()
        torch.cuda.synchronize()
        _assert_same(dict(codes=codes, scales=scales), want, "replay 1, launched as soon as the capture ended")
        x.copy_(make_operands(rows, dev, seed=134))
        want = _snap(k, x, scale, **_outs(rows, dev))
        graph.replay()
        torch.cuda.synchronize()
        _assert_same(dict(codes=codes, scales=scales), want, "replay 2, on new operand values")
        assert not left_pending, "the captured call left the initialization pending"
        assert not synchronized_more, "the captured call waited for more than the initialization's event"
    finally:
        graph.reset()


@pytest.mark.usefixtures("settled_records")
def test_warm_call_does_nothing_for_an_initialization_that_is_complete(monkeypatch):
    """Once a call has seen the initialization complete, the warm path is what it was: three calls on the original stream and
    three on the stream that initialized the pair allocate no device memory, raise nothing under
    ``set_sync_debug_mode('error')``, read or wait for no event and no stream, and -- no record being left -- do not enter the
    ordering step at all, with entry-owned and with caller-owned outputs."""
    dev = _device_or_skip()
    rows = 8
    k, x, scale, want = _warm_entry_and_reference(dev, (True, None), rows, seed=135)
    side = _pooled(dev, rows)
    pending = _park(side, lambda: k.compile(rows))
    codes, scales = k(x, scale)
    assert not pending.query(), "the call did not overlap the pending initialization (or it waited on the host)"
    torch.cuda.synchronize()
    _assert_same(dict(codes=codes, scales=scales), want, "the call that met the pending initialization")
    k(x, scale)  # the call that sees it complete
    k(x[:1], scale)  # and one for the one-row pair of the entry's compile, complete since the warm-up
    torch.cuda.synchronize()
    mine = _outs(rows, dev)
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
            k(x, scale)
            with torch.cuda.stream(side):
                k(x, scale)
            k(x, scale, **mine)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    monkeypatch.undo()
    torch.cuda.synchronize()
    assert not touched, f"a warm call behind a complete initialization touched {sorted(set(touched))}"
    assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == allocated, "a warm call allocated device memory"
    _assert_same(dict(codes=codes, scales=scales), want, "the warm calls' bytes")


@pytest.mark.usefixtures("settled_records")
def test_row_counts_initialized_on_two_streams_are_ordered_one_by_one():
    """Two row counts, each pair initialized on its own parked stream; the second stream is parked for longer.  The first row
    count is launched while both are pending and again after ITS initialization completed; the second row count is launched
    afterwards, while its own initialization is still pending: its launch still waits for it (the completion of one pair says
    nothing about another), and neither pair's bytes are disturbed."""
    dev = _device_or_skip()
    first, second = 5, 9
    k, x, scale, want_second = _warm_entry_and_reference(dev, (True, None), second, seed=136)
    want_first = _snap(k, x[:first], scale, **_outs(first, dev))
    streams = _pooled(dev, first), _pooled(dev, second)
    early = _park(streams[0], lambda: k.compile(first))
    late = _park(streams[1], lambda: k.compile(second), cycles=4 * DELAY)
    got_first = k(x[:first], scale)
    assert not early.query() and not late.query(), "the first call did not overlap both pending initializations"
    early.synchronize()  # this row count's initialization and nothing else: the other stream stays parked
    k(x[:first], scale)  # the call that sees the first pair's initialization complete
    got_second = k(x, scale)
    assert not late.query(), "the second row count's call did not overlap its pending initialization (or it waited on the host)"
    torch.cuda.synchronize()
    _assert_same(dict(zip(("codes", "scales"), got_first)), want_first, f"rows {first}, initialized on the first stream")
    _assert_same(dict(zip(("codes", "scales"), got_second)), want_second, f"rows {second}, initialized on the second stream")


@pytest.mark.usefixtures("settled_records")
@pytest.mark.parametrize("codes_reach_the_call", ("by default", "passed back"))
def test_entry_owned_codes_on_a_recycled_block_wait_for_what_its_stream_still_owes_it(codes_reach_the_call):
    """The entry-owned ``codes`` are not initialized, but their block can be a recycled one: a tensor filled and freed on the
    parked stream right before ``compile(rows)`` hands its block to the entry while its fill is still queued.  A call on the
    original stream that writes the entry's ``codes`` -- by default, or taken with ``outputs(rows)`` and passed back; its
    ``scales`` are the caller's here -- is ordered behind that fill too: the event is recorded behind everything the allocating
    stream had queued."""
    dev = _device_or_skip()
    rows = 7
    k, x, scale, want = _warm_entry_and_reference(dev, (True, None), rows, seed=137)
    side = _pooled(dev, rows)
    recycled = []

    def previous_owner_then_compile():
        old = torch.empty(rows, WIDTH // 2, dtype=U8, device=dev)
        old.fill_(0xEE)
        recycled.append(old.data_ptr())
        del old
        k.compile(rows)

    pending = _park(side, previous_owner_then_compile)
    if k.outputs(rows)["codes"].data_ptr() != recycled[0]:
        pytest.skip("the allocator did not hand the freed block to the entry: the schedule shows nothing")
    mine = _outs(rows, dev)
    passed = dict(codes=k.outputs(rows)["codes"]) if codes_reach_the_call == "passed back" else {}
    codes, scales = k(x, scale, scales=mine["scales"], **passed)
    assert not pending.query(), "the call did not overlap the pending fill (or it waited on the host)"
    torch.cuda.synchronize()
    assert codes is k.outputs(rows)["codes"] and scales is mine["scales"]
    _assert_same(dict(codes=codes, scales=scales), want, f"entry-owned codes on a recycled block, {codes_reach_the_call}")


@pytest.mark.usefixtures("settled_records")
@pytest.mark.parametrize("how", ("the pair", "its scales alone", "a view of its scales"))
def test_outputs_taken_by_the_caller_and_passed_back_wait_for_their_pending_initialization(how):
    """``outputs(rows)`` taken on a side stream behind a delay and PASSED BACK to a call on the original stream as explicit
    outputs: the pair whole; its ``scales`` beside caller-owned codes; a VIEW of its ``scales`` (another tensor object over the
    same bytes) beside caller-owned codes.  The ordering follows the allocation, not the way a tensor reached the call: the
    launch waits for the pair's zero-fill although the host does not, and every byte is that of ready caller-owned outputs.
    Unordered, the kernel's block scales are written first and the delayed zero-fill erases every live scale byte."""
    dev = _device_or_skip()
    rows = 7
    k, x, scale, want = _warm_entry_and_reference(dev, (None, None), rows, seed=138)
    pair, pending = _taken_on_a_parked_stream(dev, k, rows)
    mine = _outs(rows, dev)
    passed = {
        "the pair": dict(pair),
        "its scales alone": dict(codes=mine["codes"], scales=pair["scales"]),
        "a view of its scales": dict(codes=mine["codes"], scales=pair["scales"].view(U8)[:].view(E4M3)),
    }[how]
    assert (passed["scales"] is pair["scales"]) == (how != "a view of its scales")
    codes, scales = k(x, scale, **passed)
    assert not pending.query(), "the call did not overlap the pending initialization (or it waited on the host)"
    torch.cuda.synchronize()
    assert codes is passed["codes"] and scales is passed["scales"], "a passed output is returned as given"
    _assert_same(dict(codes=codes, scales=scales), want, f"{how}, passed back while the initialization was pending")


@pytest.mark.usefixtures("settled_records")
def test_slices_of_another_row_counts_pair_wait_for_that_pairs_pending_initialization():
    """The pair of ANOTHER row count, taken on a parked side stream and passed to a call of fewer rows as slices that start
    INSIDE it (its code rows from row 100 on, its second scale band): the launch is ordered behind the initialization of the
    pair that holds the bytes it writes -- the call's own row count has no pair and no record here -- and the band of the larger
    pair that the call does not write is zero."""
    dev = _device_or_skip()
    rows, larger = 7, 200
    k, x, scale, want = _warm_entry_and_reference(dev, (True, None), rows, seed=139)
    pair, pending = _taken_on_a_parked_stream(dev, k, larger)
    codes, scales = k(x, scale, codes=pair["codes"][100:], scales=pair["scales"][128:])
    assert not pending.query(), "the call did not overlap the pending initialization (or it waited on the host)"
    torch.cuda.synchronize()
    assert codes.data_ptr() == pair["codes"][100].data_ptr() and scales.data_ptr() == pair["scales"][128].data_ptr()
    _assert_same(dict(codes=codes[:rows], scales=scales), want, f"slices of the pair of {larger} rows, written by a call of {rows}")
    assert bool((pair["scales"][:128].view(U8) == 0).all()), "the scale band the call does not write is not zero"


@pytest.mark.usefixtures("settled_records")
def test_two_streams_with_disjoint_entry_owned_outputs_each_wait_for_the_pending_initialization():
    """``compile(rows)`` on a parked side stream, then -- both while it is pending -- a call on stream A with the entry's CODES
    and caller-owned scales and a call on stream B with caller-owned codes and the entry's SCALES.  The two launches share no
    output, so the caller need not order A against B; each is ordered behind the initialization: the record of a pending
    initialization stays for the next stream.  Dropped after the first wait, B's launch would be unordered and the delayed
    zero-fill would erase its block scales."""
    dev = _device_or_skip()
    rows = 7
    k, x_a, scale, want_a = _warm_entry_and_reference(dev, (None, None), rows, seed=140)
    x_b = make_operands(rows, dev, seed=141)
    want_b = _snap(k, x_b, scale, **_outs(rows, dev))
    mine_a, mine_b = _outs(rows, dev), _outs(rows, dev)
    stream_a, stream_b = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
    pending = _park(_pooled(dev, rows), lambda: k.compile(rows))
    with torch.cuda.stream(stream_a):
        codes_a, scales_a = k(x_a, scale, scales=mine_a["scales"])
    with torch.cuda.stream(stream_b):
        codes_b, scales_b = k(x_b, scale, codes=mine_b["codes"])
    assert not pending.query(), "the calls did not overlap the pending initialization (or one waited on the host)"
    torch.cuda.synchronize()
    owned = k.outputs(rows)
    assert codes_a is owned["codes"] and scales_a is mine_a["scales"] and codes_b is mine_b["codes"] and scales_b is owned["scales"]
    _assert_same(dict(codes=codes_a, scales=scales_a), want_a, "stream A: the entry's codes, caller-owned scales")
    _assert_same(dict(codes=codes_b, scales=scales_b), want_b, "stream B: caller-owned codes, the entry's scales")


@pytest.mark.usefixtures("settled_records")
def test_documented_capture_flow_with_entry_owned_outputs_replays_bitwise_with_eager():
    """The documented flow of a capture with ENTRY-OWNED outputs: ``compile(rows)`` for every row count -- one on the current
    stream, one on a side stream behind a delay -- then ``with torch.cuda.graph(...)`` and the calls without outputs.  A pair
    allocated before the context is entered is complete by then (the context synchronizes the device); the captured calls still
    read each pair's event, with the capture check relaxed, and the capture stays valid: both replays -- the second on new
    operand values -- write the bytes of ready caller-owned outputs."""
    dev = _device_or_skip()
    near, far = 6, 11
    k, x, scale, _ = _warm_entry_and_reference(dev, (True, None), far, seed=142)
    k.compile(near)
    _park(_pooled(dev, far), lambda: k.compile(far))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            got = {near: k(x[:near], scale), far: k(x, scale)}
        for label, seed in (("replay 1", None), ("replay 2, on new operand values", 143)):
            if seed is not None:
                x.copy_(make_operands(far, dev, seed=seed))
            for rows, (codes, scales) in got.items():
                assert codes is k.outputs(rows)["codes"] and scales is k.outputs(rows)["scales"]
                codes.fill_(0x55)
                scales.view(U8).fill_(0)
            graph.replay()
            torch.cuda.synchronize()
            for rows, (codes, scales) in got.items():
                want = _snap(k, x[:rows], scale, **_outs(rows, dev))
                _assert_same(dict(codes=codes, scales=scales), want, f"{label}: the entry-owned outputs of {rows} rows")
    finally:
        graph.reset()


@pytest.mark.usefixtures("settled_records")
@pytest.mark.parametrize("who_writes", ("another entry writes this entry's pending pair", "this entry writes another entry's pending set"))
def test_launches_across_entries_wait_for_the_pending_initialization_of_what_they_write(who_writes):
    """The records are the DEVICE's, not an entry's.  A pair is taken with ``outputs`` on a side stream parked behind a delay
    and written, from the original stream, by a WARM launch of ANOTHER entry: the NVFP4 form of ``cudnn.AddNormQuantDecode``
    writes this entry's pair, and this entry writes that one's ``codes`` / ``scales``.  Either launch is ordered behind the
    pair's zero-fill although the host does not wait; unordered, the fill erases the block scales the kernel wrote."""
    from cudnn.norm.frost.add_norm_quant_decode import AddNormQuantDecode

    dev = _device_or_skip()
    rows = 7
    k, x, scale, want = _warm_entry_and_reference(dev, (None, None), rows, seed=141)
    norm = AddNormQuantDecode(dev, WIDTH, 1e-6, add=False, bf16=False, quant="nvfp4")
    weight = torch.ones(WIDTH, dtype=BF16, device=dev)
    ready = _outs(rows, dev)
    norm(x, None, weight, scale, codes=ready["codes"], scales=ready["scales"])  # the other entry warm, and its bytes in ready outputs
    torch.cuda.synchronize()
    theirs = {name: t.clone() for name, t in ready.items()}
    taken = {}
    if who_writes.startswith("another entry"):
        pending = park(pooled(dev, lambda: _outs(rows, dev)), lambda: taken.update(k.outputs(rows)))
        norm(x, None, weight, scale, codes=taken["codes"], scales=taken["scales"])
        want = theirs
    else:
        pending = park(pooled(dev, lambda: _outs(rows, dev)), lambda: taken.update(norm.outputs(rows)))
        k(x, scale, codes=taken["codes"], scales=taken["scales"])
    assert not pending.query(), "the call did not overlap the pending initialization (or it waited on the host)"
    torch.cuda.synchronize()
    _assert_same(dict(codes=taken["codes"], scales=taken["scales"]), want, who_writes)


def test_warm_entry_rejects_a_bad_binding_before_the_compiled_kernel_is_looked_up():
    dev = _device_or_skip()
    k = make_entry(dev)
    x = make_operands(2, dev)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    want = _snap(k, x, scale)
    sentinel = _outs(2, dev, codes_fill=0x77, scales_fill=0x77)
    with pytest.raises(TypeError, match="x must be torch.bfloat16"):
        k(x.float(), scale, **sentinel)
    with pytest.raises(ValueError, match="every operand must live on one device"):
        k(x.cpu(), scale, **sentinel)
    with pytest.raises(ValueError, match=r"x must be \[rows, 5120\]"):
        k(x[:, :2048].contiguous(), scale, **sentinel)
    with pytest.raises(ValueError, match="scale must be one fp32 element"):
        k(x, torch.tensor([0.01, 0.02], device=dev), **sentinel)
    with pytest.raises(TypeError, match="scales must be torch.float8_e4m3fn"):
        k(x, scale, codes=sentinel["codes"], scales=sentinel["scales"].view(U8))
    with pytest.raises(ValueError, match="at least one row"):
        k(x[:0], scale, **sentinel)
    with pytest.raises(ValueError, match="the entry-owned codes must not overlap scale"):
        k(x, k.outputs(2)["codes"].reshape(-1)[:4].view(torch.float32))
    torch.cuda.synchronize()
    assert bool((sentinel["codes"] == 0x77).all()) and bool((sentinel["scales"].view(U8) == 0x77).all()), "a declined warm call launches nothing"
    owned = k.outputs(2)
    assert _same(owned["codes"], want["codes"]) and _same(owned["scales"], want["scales"])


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
    x = make_operands(3, other, seed=91)
    scale = scale_tensor(ODD_SCALE_BITS, other)
    codes, scales = k(x, scale)
    torch.cuda.synchronize(other)
    assert torch.cuda.current_device() == current and codes.device == other and scales.device == other
    assert_reference(codes, scales, x, scale, label="an entry on a non-current device")


@pytest.mark.parametrize("width", WIDTHS, ids=wid)
@pytest.mark.parametrize("arm, arm_id", list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS)), ids=LAUNCH_ARM_IDS)
@pytest.mark.parametrize("rows", (1, 6, 160))
def test_launch_facts_equal_the_profilers_record_of_a_launch(rows, arm, arm_id, width):
    """One call is ONE kernel launch whose profiler record equals the entry's launch facts: the kernel's name is the entry's symbol
    of the compiled form -- which carries the form's text directly behind the kernel's name -- and grid, block and shared memory
    (zero) are the launch shape: one thread block a row at width 5120, two at width 17408.  Before the first compile the entry
    names no symbol."""
    dev = _device_or_skip(width)
    k = make_entry(dev, arm, width)
    assert k.kernel_symbols_for(rows) == (), "nothing is compiled yet"
    assert k.launch_shape_for(rows).grid == (rows, LAUNCH_OF_WIDTH[width][0], 1) and k.launch_shape_for(rows).block == (LAUNCH_OF_WIDTH[width][1], 1, 1)
    x = make_operands(rows, dev, seed=95, width=width)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    record = assert_facts_equal_the_launch(k, lambda: k(x, scale), rows)
    head = SYMBOL + str(k.cfg)
    assert record.name.startswith(head + "_") and len(head) <= 100, record.name
    assert k.kernel_symbols_for(rows) == (record.name,) == k.kernel_symbols_for(kcfg.MAX_ROWS), "one compiled kernel answers every row count"
    assert k.form_for(rows) == asdict(k.cfg)


def test_code_domain_is_inside_the_bracket():
    """The enumerated code domain of the non-power-of-two plain scale (854 rows, one call): every positive and every negative bf16
    element under every scale byte.  Scales bitwise; every code inside the two-code bracket; the count of two-code elements is one
    line of the run's "measured" section (they are the elements that can see the last bit of the part's approximate reciprocals).
    No block is exact under this scale: the one-code statement of the exact blocks is ``test_matches_the_reference`` under the six
    power-of-two scales and ``test_exact_cells``."""
    dev = _device_or_skip()
    import frost_routing

    x = code_domain_operand(ODD_SCALE_BITS)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    got = _snap(_entry(dev, (True, None)), x.to(dev), scale)
    two = assert_reference(got["codes"], got["scales"], x, scale, label="the code domain")
    stored = scale_bytes_of_rows(got["scales"], x.shape[0])
    assert set(stored.unique().tolist()) == set(range(0x7F))
    zero_blocks = stored == 0
    codes = unpack_e2m1(got["codes"].cpu()).reshape(x.shape[0], BLOCKS, BLOCK)
    assert set(codes[zero_blocks].reshape(-1).tolist()) <= {0, 8}, "a zero scale byte encodes signed zeros"
    assert_codes(got["codes"], x, stored, scale, label="the code domain, blocks with a non-zero scale", blocks=~zero_blocks)
    frost_routing.measured("FP4 row quantization, the enumerated code domain", f"{two} of {x.numel()} elements have a two-code bracket; 0 outside it")


# ---------------------------------------------------------------------------------------------------------------------------
# the gate / up source (``source="swiglu"``), host-only: the argument, the binding, the overlap rule, the list of compute
# capabilities, the reference's own checks, the rendering
# ---------------------------------------------------------------------------------------------------------------------------
SWIGLU_COLUMNS = 2 * SWIGLU_WIDTH
SWIGLU_BLOCKS = SWIGLU_WIDTH // BLOCK
I16 = torch.int16
#: the row counts of the source's reference cell: one row, the first row behind 64, one whole scale band, the row ceiling
SWIGLU_ROWS = (1, 65, 128, 8192)


def _swiglu_cfg(arm=(None, None)):
    return _cfg(arm, SWIGLU_WIDTH, SWIGLU)


def _swiglu_host_operands(rows=3, own=True):
    """Served CPU operands of the gate / up source: ``x`` of twice the width, everything else as at that width."""
    ops = _host_operands(rows, own, width=SWIGLU_WIDTH)
    ops["x"] = torch.zeros(rows, SWIGLU_COLUMNS, dtype=BF16)
    return ops


def _swiglu_check(ops, **kw):
    return entry.check_support(_swiglu_cfg(), ops["x"], ops["scale"], ops.get("codes"), ops.get("scales"), **kw)


@pytest.mark.cpu_only_test
def test_swiglu_source_is_one_field_of_the_form_and_moves_no_launch_quantity():
    """The source is ONE field of the config (the compile key, the form text, ``form_for``); under it ``x`` has twice the width's
    columns and every launch quantity, both empty tables, the outputs' shapes and the launch shape are those of the default
    source at the width.  The default source keeps its config, its form text and its spelling: an entry built without the
    argument and one built with ``source=None`` are the same form.  ``source`` is keyword-only and the last parameter.  The
    widest operand of a source stays inside the signed 32-bit element index: an invariant of the constants."""
    import inspect

    assert kcfg.SOURCES == (None, "swiglu") and kcfg.SOURCE_SWIGLU == SWIGLU and kcfg.SWIGLU_SERVED_WIDTH == (SWIGLU_WIDTH,) == (17408,)
    assert (kcfg.SWIGLU_TILE, kcfg.SWIGLU_HALF, kcfg.SOURCE_MAX_COLUMNS) == (128, 64, 2) and kcfg.SWIGLU_HALF == SWIGLU_HALF == kcfg.SF_ATOM_COLS * kcfg.BLOCK
    assert kcfg.SOURCE_MAX_COLUMNS * kcfg.MAX_ROWS * kcfg.MAX_WIDTH == 536_870_912 <= kcfg.ROW_ADDRESS_LIMIT
    default, form = _cfg(width=SWIGLU_WIDTH), _swiglu_cfg()
    assert default.SOURCE is None and not default.SWIGLU and default.X_COLUMNS == SWIGLU_WIDTH
    assert form.SOURCE == SWIGLU and form.SWIGLU and form.X_COLUMNS == SWIGLU_COLUMNS == 34816
    assert form == replace(default, SOURCE=SWIGLU) and form != default
    derived = ("ROW_CTAS", "THREADS", "WARPS", "SMEM_BYTES", "SF_BLOCKS", "SF_ATOMS", "CTAS_PER_SM", "LAUNCH_ARM")
    assert all(getattr(form, name) == getattr(default, name) for name in derived), "the source moves no launch quantity"
    assert kcfg.smem_table(form) == () and kcfg.barrier_ledger(form) == {}
    for arm, arm_id in zip(LAUNCH_ARMS, LAUNCH_ARM_IDS):
        text, arm_text = str(_swiglu_cfg(arm)), arm_id.replace("-", "_")
        assert text == f"w17408_swiglu_{arm_text}" and str(_cfg(arm, SWIGLU_WIDTH)) == f"w17408_{arm_text}"
        assert len(SYMBOL + text) <= 100 and re.fullmatch(r"[a-z0-9_]+", text)
    forms = ((WIDTH, None), (SWIGLU_WIDTH, None), (SWIGLU_WIDTH, SWIGLU))
    assert len({str(_cfg(arm, width, source)) for arm in LAUNCH_ARMS for width, source in forms}) == 9, "no two forms share a form text"
    assert entry.make_cfg(SWIGLU_WIDTH, source=None) == entry.make_cfg(SWIGLU_WIDTH) == kcfg.Cfg(SWIGLU_WIDTH, False, False)
    assert asdict(form) == dict(WIDTH=SWIGLU_WIDTH, PDL=False, PDL_RELEASE=False, SOURCE="swiglu")
    k, plain = make_entry("cpu", (True, None), SWIGLU_WIDTH, SWIGLU), make_entry("cpu", (True, None), SWIGLU_WIDTH)
    assert k.cfg == _swiglu_cfg((True, None)) and k.key() == (k.cfg,) != plain.key()
    assert k.form_for(7) == dict(WIDTH=SWIGLU_WIDTH, PDL=True, PDL_RELEASE=True, SOURCE="swiglu") and plain.form_for(7)["SOURCE"] is None
    assert json.loads(json.dumps(k.form_for(7))) == k.form_for(7)
    assert k.launch_shape_for(8192) == plain.launch_shape_for(8192) == ((8192, 2, 1), (544, 1, 1), 0)
    assert {name: tuple(t.shape) for name, t in k.outputs(3).items()} == {name: tuple(t.shape) for name, t in plain.outputs(3).items()}
    assert tuple(k.outputs(3)["codes"].shape) == (3, SWIGLU_WIDTH // 2) and tuple(k.outputs(3)["scales"].shape) == (128, SWIGLU_BLOCKS)
    parameters = list(inspect.signature(entry.RowQuantizeFp4Decode.__init__).parameters.values())
    assert [p.name for p in parameters] == ["self", "device", "width", "pdl", "pdl_release", "source"]
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is None for p in parameters[3:])
    assert cudnn.RowQuantizeFp4Decode is entry.RowQuantizeFp4Decode


@pytest.mark.cpu_only_test
def test_source_argument_declines_by_type_by_value_and_by_width():
    """The accept / reject pairs of the argument, without torch: ``None`` and ``"swiglu"`` are the sources; another ``str`` is a
    ``ValueError`` that names both, another type a ``TypeError``; the gate / up source is served at width 17408 and declined
    by name at width 5120, which the default source serves.  The width's own declines come first, and the launch knobs
    decline under the source as they do without it."""
    for bad in (1, 0, True, 1.0, b"swiglu", ("swiglu",)):
        with pytest.raises(TypeError, match=rf"source must be a str or None, got {type(bad).__name__}$"):
            entry.make_cfg(SWIGLU_WIDTH, source=bad)
    values = r"source must be None \(x holds the values to quantize\) or 'swiglu' \(x holds the gate and up halves\); got "
    for bad in ("gate_up", "SWIGLU", "", "swiglu ", "None"):
        with pytest.raises(ValueError, match=values + re.escape(repr(bad)) + "$"):
            entry.make_cfg(SWIGLU_WIDTH, source=bad)
    with pytest.raises(NotImplementedError, match=r"serves the swiglu source at width 17408 \(validated\); got width 5120$"):
        entry.make_cfg(WIDTH, source=SWIGLU)
    assert entry.make_cfg(WIDTH, source=None) == entry.make_cfg(WIDTH) and entry.make_cfg(SWIGLU_WIDTH, source=SWIGLU).SOURCE == SWIGLU
    with pytest.raises(TypeError, match="width must be an int"):
        entry.make_cfg("17408", source=SWIGLU)
    with pytest.raises(ValueError, match=r"width must be a multiple of 512 .* got 34816$"):
        entry.make_cfg(SWIGLU_COLUMNS, source=SWIGLU)  # the width is the quantized row's: twice it is outside the structure
    with pytest.raises(NotImplementedError, match=r"serves width 5120, 17408 \(validated\); got width 18432$"):
        entry.make_cfg(18432, source=SWIGLU)
    with pytest.raises(TypeError, match="pdl must be a bool or None"):
        entry.make_cfg(SWIGLU_WIDTH, pdl=1, source=SWIGLU)
    with pytest.raises(ValueError, match="needs pdl=True"):
        entry.make_cfg(SWIGLU_WIDTH, pdl_release=True, source=SWIGLU)
    with pytest.raises(TypeError, match="source must be a str or None, got int"):
        kcfg.validate_cfg(kcfg.Cfg(SWIGLU_WIDTH, False, False, 1))
    with pytest.raises(ValueError, match=values + "'gate'$"):
        kcfg.validate_cfg(kcfg.Cfg(SWIGLU_WIDTH, False, False, "gate"))
    assert kcfg.validate_cfg(kcfg.Cfg(SWIGLU_WIDTH, True, True, SWIGLU)) == _swiglu_cfg((True, None))
    assert kcfg.validate_source(None) is None and kcfg.validate_source("swiglu") == "swiglu"
    with pytest.raises(ValueError, match=values + "'gate_up'$"):
        entry.RowQuantizeFp4Decode("cpu", SWIGLU_WIDTH, source="gate_up")
    with pytest.raises(TypeError):
        entry.RowQuantizeFp4Decode("cpu", SWIGLU_WIDTH, None, None, SWIGLU)  # keyword-only


@pytest.mark.cpu_only_test
def test_swiglu_source_binds_x_of_twice_the_width_and_declines_every_other_x():
    """Under the gate / up source ``x`` is ``[rows, 2 x width]`` and nothing else: the accept half at 1, 3 and 129 rows and at
    the row ceiling; the reject half names the columns, the source and the width -- an ``x`` of the width (the default
    source's operand), one row too many, a wrong dtype, a strided view, a misaligned base -- and the outputs keep the WIDTH's
    shapes.  The default source at the same width keeps its own text and declines the gate / up operand."""
    ops = _swiglu_host_operands()
    for rows in (1, 3, 129):
        for own in (True, False):
            assert _swiglu_check(_swiglu_host_operands(rows, own), device_cc=(10, 0)) == rows
    ceiling = dict(x=torch.empty(kcfg.MAX_ROWS + 1, SWIGLU_COLUMNS, dtype=BF16), scale=ops["scale"])
    assert _swiglu_check(dict(ceiling, x=ceiling["x"][: kcfg.MAX_ROWS]), device_cc=(10, 0)) == kcfg.MAX_ROWS
    shape = r"x must be \[rows, 34816\] with at least one row under the swiglu source \(the gate and up halves of a row of width 17408\); got "
    declines = {
        "x-of-the-width": (dict(ops, x=torch.zeros(3, SWIGLU_WIDTH, dtype=BF16)), ValueError, shape + r"\(3, 17408\)$"),
        "x-1d": (dict(ops, x=ops["x"].reshape(-1)), ValueError, shape),
        "zero-rows": (dict(ops, x=ops["x"][:0]), ValueError, shape + r"\(0, 34816\)$"),
        "rows-above-the-ceiling": (ceiling, NotImplementedError, "serves at most 8192 rows per call; got 8193"),
        "x-fp16": (dict(ops, x=ops["x"].half()), TypeError, "x must be torch.bfloat16"),
        "x-not-contiguous": (dict(ops, x=torch.zeros(3, 2 * SWIGLU_COLUMNS, dtype=BF16)[:, ::2]), NotImplementedError, "needs x contiguous"),
        "x-misaligned": (dict(ops, x=_misaligned(BF16, (3, SWIGLU_COLUMNS), 4)), ValueError, "x must start at a 16-byte aligned address for its 128-bit loads"),
        "codes-of-the-x-width": (dict(ops, codes=torch.zeros(3, SWIGLU_WIDTH, dtype=U8)), ValueError, r"codes must be \[>= 3, 8704\]; got \(3, 17408\)$"),
        "scales-of-the-x-width": (dict(ops, scales=torch.zeros(128, 2 * SWIGLU_BLOCKS, dtype=E4M3)), ValueError, r"scales must be \[>= 128, 1088\]"),
    }
    for name, (case, error, pattern) in declines.items():
        with pytest.raises(error, match=pattern):
            _swiglu_check(case, device_cc=(10, 0))
        with pytest.raises(error, match=pattern):
            entry.check_binding(_swiglu_cfg(), case["x"], case["scale"], case.get("codes"), case.get("scales"))
    with pytest.raises(ValueError, match=r"x must be \[rows, 17408\] with at least one row; got \(3, 34816\)$"):
        _check(ops, SWIGLU_WIDTH, device_cc=(10, 0))


def _swiglu_overlap_buffers(rows=3):
    """ONE byte buffer under an ``x`` of the gate / up source and code rows at four places: ``behind`` starts at the first byte
    behind ``x``'s last element; ``upper`` starts at the byte of element ``rows x width`` -- the first element behind the
    default source's range at that width; ``last`` covers the last sixteen bytes of ``x``; ``lower`` starts at its first byte."""
    x_bytes, code_bytes = rows * SWIGLU_COLUMNS * 2, rows * (SWIGLU_WIDTH // 2)
    raw = torch.zeros(x_bytes + code_bytes + 64, dtype=U8)
    raw = raw[(-raw.data_ptr()) % 16 :]
    x = raw[:x_bytes].view(BF16).reshape(rows, SWIGLU_COLUMNS)
    at = lambda offset: raw[offset : offset + code_bytes].reshape(rows, SWIGLU_WIDTH // 2)  # noqa: E731
    return x, dict(behind=at(x_bytes), upper=at(x_bytes // 2), last=at(x_bytes - 16), lower=at(0))


@pytest.mark.cpu_only_test
def test_swiglu_source_overlap_rule_covers_both_halves_of_x():
    """A launch of the gate / up source reads ``rows x 2 x width`` elements of ``x``, and the overlap rule reads that range:
    ``codes`` that start at the first byte BEHIND it are accepted; ``codes`` laid over the upper half of ``x`` -- every byte
    of them behind element ``rows x width``, where the default source's range at that width ends -- over its last sixteen
    bytes, or over its first bytes are declined by name, and so are ``scales`` laid over the upper half.  The default source
    on the lower half of the same bytes accepts the codes over the upper half: the range follows the form.  The same rule
    holds for an output the call does not pass (the entry's own buffer of the row count, stood in for here by tensors of
    the byte buffer): declined over the upper half, and with the buffer behind ``x`` the call reaches the next gate, the
    device's.  CPU tensors: nothing compiles."""
    rows = 3
    x, codes = _swiglu_overlap_buffers(rows)
    ops = _swiglu_host_operands(rows)
    assert codes["upper"].data_ptr() - x.data_ptr() == rows * SWIGLU_WIDTH * 2 and codes["behind"].data_ptr() - x.data_ptr() == x.numel() * 2
    assert _swiglu_check(dict(ops, x=x, codes=codes["behind"]), device_cc=(10, 0)) == rows
    for where in ("upper", "last", "lower"):
        with pytest.raises(ValueError, match="codes must not overlap x$"):
            _swiglu_check(dict(ops, x=x, codes=codes[where]), device_cc=(10, 0))
    one = _swiglu_host_operands(1)
    band = x.view(U8).reshape(-1)[SWIGLU_COLUMNS : SWIGLU_COLUMNS + 128 * SWIGLU_BLOCKS].view(E4M3).reshape(128, SWIGLU_BLOCKS)
    assert band.data_ptr() - x.data_ptr() == SWIGLU_WIDTH * 2, "the scale band starts at the first element behind the lower half of one row"
    with pytest.raises(ValueError, match="scales must not overlap x$"):
        _swiglu_check(dict(one, x=x[:1], scales=band), device_cc=(10, 0))
    lower_half = x.reshape(-1)[: rows * SWIGLU_WIDTH].reshape(rows, SWIGLU_WIDTH)
    assert _check(dict(ops, x=lower_half, codes=codes["upper"]), SWIGLU_WIDTH, device_cc=(10, 0)) == rows, "the default source reads the lower half only"
    with pytest.raises(ValueError, match="codes must not overlap x$"):
        _check(dict(ops, x=lower_half, codes=codes["lower"]), SWIGLU_WIDTH, device_cc=(10, 0))
    k = make_entry("cpu", width=SWIGLU_WIDTH, source=SWIGLU)
    fresh = torch.zeros(128, SWIGLU_BLOCKS, dtype=E4M3)
    k.buffers[rows] = dict(codes=codes["upper"], scales=fresh)
    with pytest.raises(ValueError, match="the entry-owned codes must not overlap x .*pass a caller-owned codes"):
        k(x, ops["scale"])
    k.buffers[rows] = dict(codes=codes["behind"], scales=fresh)
    with pytest.raises(NotImplementedError, match="serves CUDA devices only"):  # the checks passed: the next gate is the device's
        k(x, ops["scale"])
    assert not k.compiled


@pytest.mark.cpu_only_test
def test_swiglu_source_is_served_by_its_own_list_of_compute_capabilities(monkeypatch):
    """The gate / up source has its OWN list (``SOURCE_CC``): compute capability 10.0 and 10.7.  Every other 10.x part declines
    it BY NAME with a text that names the source, its listed capabilities, the part and what lists a capability.  The accept /
    reject pair of each class, in ``check_support`` and on the path a caller reaches (``compile()``, ``compile(rows)`` and the
    first call, on modelled part facts: no device is touched); the decline sits behind the class gate and in front of the DSL
    gates, and a declined compile builds and allocates nothing.  ONE list is read per form: the default source's answers at the
    width are those of the width's list alone, and -- the two lists name the same parts today -- with either list shortened to
    10.0 in the model, 10.7 declines the form of THAT list by name and keeps serving the other."""
    from cudnn.frost import buffers

    assert entry.SOURCE_CC == {SWIGLU: ((10, 0), (10, 7))} and entry.WIDTH_CC == {WIDE_WIDTH: ((10, 0), (10, 7))}
    ops, default_ops = _swiglu_host_operands(), _host_operands(width=SWIGLU_WIDTH)
    listed, unlisted = ((10, 0), (10, 7)), ((10, 3), (10, 1), (10, 9))

    def text(cc):
        here = rf"{cc[0]}\.{cc[1]}"
        served = rf"serves the swiglu source on compute capability 10\.0, 10\.7; this device is {here}\. "
        return served + rf".* device tests of that source have passed on it, and they have not on {here}$"

    form, default = _swiglu_cfg(), _cfg(width=SWIGLU_WIDTH)
    for cc in listed:
        assert _swiglu_check(ops, device_cc=cc) == 3 and entry.source_cc_error(SWIGLU, cc) is None and entry.form_cc_error(form, cc) is None
    for cc in unlisted:
        with pytest.raises(NotImplementedError, match=text(cc)):
            _swiglu_check(ops, device_cc=cc)
        message = entry.source_cc_error(SWIGLU, cc)
        assert entry.form_cc_error(form, cc) == message and "width" not in message, "the source's decline names the source's list, not the width's"
    with monkeypatch.context() as model:  # the source's list alone shortened: 10.7 declines the source and serves the default source
        model.setattr(entry, "SOURCE_CC", {SWIGLU: ((10, 0),)})
        with pytest.raises(NotImplementedError, match=r"serves the swiglu source on compute capability 10\.0; this device is 10\.7\. "):
            _swiglu_check(ops, device_cc=(10, 7))
        assert _check(default_ops, SWIGLU_WIDTH, device_cc=(10, 7)) == 3 and entry.form_cc_error(default, (10, 7)) is None
    with monkeypatch.context() as model:  # the width's list alone shortened: 10.7 declines the default source and serves the source
        model.setattr(entry, "WIDTH_CC", {WIDE_WIDTH: ((10, 0),)})
        with pytest.raises(NotImplementedError, match=r"serves width 17408 on compute capability 10\.0; this device is 10\.7\. "):
            _check(default_ops, SWIGLU_WIDTH, device_cc=(10, 7))
        assert _swiglu_check(ops, device_cc=(10, 7)) == 3 and entry.form_cc_error(form, (10, 7)) is None
    assert all(entry.source_cc_error(None, cc) is None for cc in listed + unlisted)
    assert all(entry.form_cc_error(default, cc) == entry.width_cc_error(SWIGLU_WIDTH, cc) for cc in listed + unlisted)
    with pytest.raises(NotImplementedError, match=r"serves compute capability 10\.x \(SM100-class\); this device is 9\.0"):
        _swiglu_check(ops, device_cc=(9, 0))  # another class is declined as a class
    for cc in unlisted:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
        k = make_entry("cuda:0", width=SWIGLU_WIDTH, source=SWIGLU)  # the entry constructs: the part is known at compile()
        for rows in (None, 3):
            with pytest.raises(NotImplementedError, match=text(cc)):
                k.compile(rows)
        with monkeypatch.context() as bound:  # the first call compiles: with the binding checks stood in for, it reaches the same gate
            bound.setattr(entry, "check_binding", lambda *args, **kwargs: 3)
            with pytest.raises(NotImplementedError, match=text(cc)):
                k(ops["x"], ops["scale"])
        with monkeypatch.context() as bound:  # in front of the DSL gates
            bound.setattr(buffers, "_DSL_STATE", (False, None))
            with pytest.raises(NotImplementedError, match=text(cc)):
                k.compile()
        assert not k.compiled and not k.buffers and not k._buffer_views, "a declined compile builds and allocates nothing"
    monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))  # a listed part passes the gate and reaches the next one
    for cc in listed:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cc=cc: cc)
        k = make_entry("cuda:0", width=SWIGLU_WIDTH, source=SWIGLU)
        with pytest.raises(NotImplementedError, match="requires nvidia-cutlass-dsl >= 4.8.0; the CuTe DSL is not installed"):
            k.compile()
        assert not k.compiled and not k.buffers


def _model_the_dsl_compiler(model, compiler):
    """In ``model`` (a ``monkeypatch`` context): the compiler the DSL bound is ``compiler``, and the DSL's package is blocked,
    so that a ``compile()`` which goes past its gates fails at that package's import -- the first step behind them -- by its
    name, and a declined one raises its decline in front of it."""
    model.setattr(entry, "dsl_compiler_cuda_version", lambda: compiler)
    model.setitem(sys.modules, "cutlass", None)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", ((10, 0), (10, 7)), ids=lambda cc: f"cc{cc[0]}.{cc[1]}")
def test_swiglu_source_is_served_from_the_compiler_it_is_qualified_with(cc, monkeypatch):
    """The gate / up source has its OWN compiler gate (``SOURCE_MIN_COMPILER``: CUDA 13.4, the compiler its device tests ran
    with), the same on every part of its list.  The accept / reject pair per part and compiler, on a MODELLED DSL (its
    version, its target list and the compiler it bound are stood in for: no device is touched and no DSL is imported).

    ACCEPT, CUDA 13.4 and later: the gates return nothing and ``compile()`` goes past them -- with the DSL's package blocked
    in the model it fails at that package's import, the first step behind the gates.  DECLINE, the CUDA 12.9 flavour and
    CUDA 13.3: a ``NotImplementedError`` in ``compile()``, ``compile(rows)`` and the first call, in front of that import;
    the text names the source, the compiler it is qualified with and the one found; nothing is built or allocated.  On
    cc 10.7 the part's own compiler gate answers first (the ``sm_107a`` target); with that gate's floor modelled away the
    source's gate declines by its own text there too, so it does not lean on the part's.

    THE DEFAULT SOURCE'S GATE IS UNCHANGED: under the CUDA 12.9 flavour its answers are those of the part's gate alone --
    served on cc 10.0 and 10.3 (its ``compile()`` goes past the gates on cc 10.0), declined on cc 10.7 by the part's text --
    and naming no source is naming the default one."""
    from cudnn.frost import buffers

    assert entry.SOURCE_MIN_COMPILER == {SWIGLU: (13, 4)}
    assert set(entry.SOURCE_MIN_COMPILER) == set(entry.SOURCE_CC) == {s for s in kcfg.SOURCES if s is not None}, "every source has a list and a compiler"
    assert cc in entry.SOURCE_CC[SWIGLU]
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cc)
    ops = _swiglu_host_operands()
    past_the_gates = "cutlass"  # the blocked import's error names the package

    def source_text(found):
        qualified = r"serves the swiglu source under a CuTe DSL whose compiler is CUDA 13\.4 or later: the source is qualified with that compiler "
        return qualified + rf"and has not run under an older one; the installed DSL compiles with CUDA {found[0]}\.{found[1]}\. .*nvidia-cutlass-dsl\[cu13\]"

    for compiler in ((13, 4), (13, 6), (14, 0)):
        with monkeypatch.context() as model:
            _model_the_dsl_compiler(model, compiler)
            assert entry.source_compiler_error(SWIGLU) is None and entry._dsl_error(cc, SWIGLU) is None, compiler
            k = make_entry("cuda:0", width=SWIGLU_WIDTH, source=SWIGLU)
            with pytest.raises(ImportError, match=past_the_gates):
                k.compile()
            assert not k.compiled and not k.buffers
    for compiler in ((12, 9), (13, 3)):
        with monkeypatch.context() as model:
            _model_the_dsl_compiler(model, compiler)
            own = entry.source_compiler_error(SWIGLU)
            assert own is not None and re.search(source_text(compiler), own) and own.startswith(entry.NAME), own
            msg = entry._dsl_error(cc, SWIGLU)
            if cc == (10, 7):  # the part's gate is in front: the sm_107a target's text, the same compiler asked for
                assert msg == entry._dsl_compiler_error(cc) and "compute capability 10.7" in msg and "CUDA 13.4 or later" in msg
                with monkeypatch.context() as part:  # the part's floor modelled away: the source's gate declines on its own
                    part.setattr(entry, "SM107_MIN_COMPILER", (12, 0))
                    assert entry._dsl_compiler_error(cc) is None and entry._dsl_error(cc, SWIGLU) == own
                    with pytest.raises(NotImplementedError, match=re.escape(own) + "$"):
                        make_entry("cuda:0", width=SWIGLU_WIDTH, source=SWIGLU).compile()
            else:
                assert msg == own
            assert f"compiles with CUDA {compiler[0]}.{compiler[1]}" in msg and "cu13" in msg
            k = make_entry("cuda:0", width=SWIGLU_WIDTH, source=SWIGLU)  # the entry constructs: the compiler is read at compile()
            for rows in (None, 3):
                with pytest.raises(NotImplementedError, match=re.escape(msg) + "$"):
                    k.compile(rows)
            with monkeypatch.context() as call:  # the first call compiles: with the binding checks stood in for, it reaches the same gate
                call.setattr(entry, "check_binding", lambda *args, **kwargs: 3)
                with pytest.raises(NotImplementedError, match=re.escape(msg) + "$"):
                    k(ops["x"], ops["scale"])
            assert not k.compiled and not k.buffers and not k._buffer_views, "a declined compile builds and allocates nothing"
    with monkeypatch.context() as model:  # the default source under the CUDA 12.9 flavour: the part's gate alone, as without the source
        _model_the_dsl_compiler(model, (12, 9))
        assert entry.source_compiler_error(None) is None
        assert entry._dsl_error((10, 0)) is None and entry._dsl_error((10, 3)) is None
        assert entry._dsl_error((10, 7)) == entry._dsl_compiler_error((10, 7)) and "swiglu" not in entry._dsl_error((10, 7))
        assert all(entry._dsl_error(part, None) == entry._dsl_error(part) for part in ((10, 0), (10, 3), (10, 7)))
        k = make_entry("cuda:0", width=SWIGLU_WIDTH)
        if cc == (10, 7):
            with pytest.raises(NotImplementedError, match=r"on compute capability 10\.7 requires a CuTe DSL whose compiler is CUDA 13\.4 or later"):
                k.compile()
        else:
            with pytest.raises(ImportError, match=past_the_gates):
                k.compile()
        assert not k.compiled and not k.buffers


def _patterns(values):
    """The 16-bit patterns of bf16 values (host int64)."""
    return values.view(I16).to(torch.int64) & 0xFFFF


@pytest.mark.cpu_only_test
def test_swiglu_reference_rounds_once_and_separates_other_chains():
    """Why the gate / up reference says what it says.

    THE ONE ROUNDING (``bf16_round_once``): every finite bf16 value is its own rounding; every midpoint of two neighbours goes
    to the EVEN one, in both signs; one fp64 step above or below a midpoint goes to the NEARER neighbour whatever its parity
    -- where rounding through fp32 first lands on the midpoint and then on the even neighbour: 16,320 of those 32,639 values
    differ between the two; ``(2 - 2^-8) x 2^127`` and everything above is an infinity, the value below it the largest finite
    one; a zero keeps its sign.

    THE BRACKET (``swiglu_value_bracket``) on 64 seeded rows: it is ONE value wherever the SiLU is the identity (from 16.75 up,
    not at 16.625) and for all but a small share of the other elements; a model of the kernel's chain -- its fp32 steps with
    exact functions rounded once each -- is inside it for EVERY element; four other chains are outside it for a large share:
    the SiLU of the up value times the gate, the SiLU rounded to bf16 before the product (two roundings), the product
    truncated to bf16, and the plain product.

    THE EXACT CASE (``swiglu_exact_case``): every product of the tie row is an exact tie of the one rounding, and its value is
    the even neighbour -- below the product for some elements and above it for others; the rows inside the reference's domain
    have ONE value in the bracket, the stated one; the far-negative row is outside the domain and is refused."""
    patterns = torch.arange(BF16_FINITE, dtype=torch.int64)
    values = bf16_from_patterns(patterns).double()
    assert torch.equal(_patterns(bf16_round_once(values)), patterns) and torch.equal(_patterns(bf16_round_once(-values)), patterns | 0x8000)
    mid = (values[:-1] + values[1:]) / 2
    even = torch.where(patterns[:-1] % 2 == 0, patterns[:-1], patterns[1:])
    assert torch.equal(_patterns(bf16_round_once(mid)), even) and torch.equal(_patterns(bf16_round_once(-mid)), even | 0x8000)
    assert torch.equal(_patterns(mid.float().bfloat16()), even), "the midpoints are fp32 values: one rounding from fp32 is the same statement"
    above, below = torch.nextafter(mid, values[1:]), torch.nextafter(mid, values[:-1])
    assert torch.equal(_patterns(bf16_round_once(above)), patterns[1:]) and torch.equal(_patterns(bf16_round_once(below)), patterns[:-1])
    twice = _patterns(above.float().bfloat16())
    assert int((twice != patterns[1:]).sum()) == 16320 == int((patterns[1:] % 2 == 1).sum()), "rounding through fp32 lands on the even neighbour"
    top, threshold = float(values[-1]), (2.0 - 2.0**-8) * 2.0**127
    edge = torch.tensor([top, threshold, 2.0**128, -threshold, 0.0, -0.0], dtype=torch.float64)
    edge = torch.cat([edge, torch.nextafter(torch.tensor([threshold], dtype=torch.float64), torch.zeros(1, dtype=torch.float64))])
    assert bf16_round_once(edge).float().tolist() == [top, float("inf"), float("inf"), -float("inf"), 0.0, -0.0, top]
    assert _patterns(bf16_round_once(edge[4:6])).tolist() == [0x0000, 0x8000]

    gate, up = make_gate_up(64, seed=3)
    lo, hi = swiglu_value_bracket(gate, up)
    identity, undecided = silu_identity(gate), _patterns(lo) != _patterns(hi)
    assert silu_identity(torch.tensor([16.625, SILU_IDENTITY_FROM]).bfloat16()).tolist() == [False, True]
    assert bool(identity.any()) and not bool((undecided & identity).any()), "the value is exact where the SiLU is the identity"
    assert 0 < int(undecided.sum()) < gate.numel() // 100, f"{int(undecided.sum())} of {gate.numel()} values are undecided"
    assert torch.equal(_patterns(lo[identity]), _patterns(bf16_round_once(gate.double() * up.double())[identity]))
    inside = lambda v: (_patterns(v) == _patterns(lo)) | (_patterns(v) == _patterns(hi))  # noqa: E731
    g, u, constant = gate.float(), up.float(), torch.tensor(0xBFB8AA3B - (1 << 32), dtype=torch.int32).view(torch.float32)
    silu = lambda a: a / (1.0 + torch.exp2((a * constant).double()).float())  # noqa: E731
    model = (silu(g) * u).bfloat16()
    assert bool(inside(model).all()), f"{int((~inside(model)).sum())} values of the model of the kernel's chain are outside the bracket"
    product = silu(g) * u
    others = {
        "the SiLU of the up value times the gate": (silu(u) * g).bfloat16(),
        "the SiLU rounded to bf16 before the product": (silu(g).bfloat16().float() * u).bfloat16(),
        "the product truncated to bf16": bf16_from_patterns(product.view(torch.int32).to(torch.int64) >> 16),
        "the product without the SiLU": (g * u).bfloat16(),
    }
    for name, other in others.items():
        outside = int((~inside(other)).sum())
        assert outside > gate.numel() // 20, f"{name}: only {outside} of {gate.numel()} values leave the bracket"

    case = swiglu_exact_case()
    tie = SWIGLU_EXACT_ROWS["ties"]
    p, v = case["product"][tie], case["v"][tie].double()
    spacing = torch.exp2((torch.frexp(p.abs())[1] - 8).double())
    assert bool(((v - p).abs() == spacing / 2).all()), "every product of the tie row is an exact tie of the rounding to bf16"
    assert bool(((v.abs() / spacing) % 2 == 0).all()) and bool((v.abs() > p.abs()).any()) and bool((v.abs() < p.abs()).any()), "to the even neighbour"
    inside_domain = [r for name, r in SWIGLU_EXACT_ROWS.items() if name != "far_negative"]
    lo, hi = swiglu_value_bracket(case["gate"][inside_domain], case["up"][inside_domain])
    assert torch.equal(_patterns(lo), _patterns(hi)) and torch.equal(_patterns(lo), _patterns(case["v"][inside_domain]))
    with pytest.raises(AssertionError, match="gates above -80"):
        swiglu_value_bracket(case["gate"][SWIGLU_EXACT_ROWS["far_negative"]][None], case["up"][SWIGLU_EXACT_ROWS["far_negative"]][None])
    zeros = case["v"][[SWIGLU_EXACT_ROWS["zero_gates"], SWIGLU_EXACT_ROWS["far_negative"]]]
    assert bool((zeros.float() == 0).all()) and _patterns(zeros[0, :4]).tolist() == [0, 0x8000, 0x8000, 0]
    assert _patterns(zeros[1, :4]).tolist() == [0x8000, 0, 0x8000, 0], "a far-negative gate: a zero of the sign opposite to the up value's"
    largest = case["v"][SWIGLU_EXACT_ROWS["largest"]].float()
    assert largest[:2].tolist() == [2.0**127, -top] and bool((largest.reshape(-1, BLOCK)[:, 2:] == 0).all())


#: the opcode counts of every rendering of the gate / up source: the default source's, two more 128-bit loads and, per element,
#: the SiLU's multiply, exponential, add and division, the product and the one rounding to bf16 with its widening back
SWIGLU_PTX_PINS = dict(
    PTX_PINS,
    **{"ld.global.v4.b32": 4, "mul.f32": 51, "ex2.approx.ftz.f32": 16, "add.f32": 16, "div.approx.f32": 16, "cvt.rn.bf16.f32": 16, "cvt.f32.bf16": 16},
)
_SILU_BLOCK = r"mul\.f32 t, (%\w+), 0fBFB8AA3B; ex2\.approx\.ftz\.f32 e, t; add\.f32 d, e, 0f3F800000; div\.approx\.f32 (%\w+), (%\w+), d;"
_ROUNDED_PRODUCT = r"mul\.f32\s+(%\w+),\s*(%\w+),\s*(%\w+);\s*cvt\.rn\.bf16\.f32\s+(%\w+),\s*\1;\s*cvt\.f32\.bf16\s+(%\w+),\s*\4;"


def _swiglu_value_wiring(ptx):
    """Which register reaches which operand in a rendering of the gate / up source, from its PTX: ``(values, facts)``.
    ``values`` maps the register of each rounded product to ``((load, element) of its gate, (load, element) of its up value)``
    -- ``load`` the 128-bit load in program order, ``element`` 0 .. 7 inside it -- for every product whose first factor is the
    SiLU block's result on ONE register (argument and dividend the same) and whose result is rounded to bf16 and widened
    back.  ``facts``: the sixteen magnitudes of the block maximum are those sixteen values; each value is multiplied ONCE
    more (by the encode scale); no loaded gate or up value reaches a multiply outside its SiLU block and its product."""
    text = ptx[ptx.index(".entry") :]
    element = {}
    for load, words in enumerate(re.findall(r"ld\.global\.v4\.b32\s*\{\s*(%\w+),\s*(%\w+),\s*(%\w+),\s*(%\w+)\s*\}", text)):
        for index, word in enumerate(words):
            halves = re.search(
                r"mov\.b32\s*\{l,\s*h\},\s*" + re.escape(word) + r";\s*mov\.b32\s+(%\w+),\s*\{0,\s*l\};\s*mov\.b32\s+(%\w+),\s*\{0,\s*h\};", text
            )
            if halves:
                element[halves.group(1)], element[halves.group(2)] = (load, 2 * index), (load, 2 * index + 1)
    copies = dict(re.findall(r"mov\.f32\s+(%\w+),\s*(%\w+);", text))
    origin = lambda register: element.get(copies.get(register, register), element.get(register))  # noqa: E731
    silu = {out: argument for argument, out, dividend in re.findall(_SILU_BLOCK, text) if argument == dividend}
    values = {}
    for product in re.finditer(_ROUNDED_PRODUCT, text):
        a, b, value = product.group(2), product.group(3), product.group(5)
        gate, up = (a, b) if a in silu else (b, a)
        if gate in silu:
            values[value] = (origin(silu[gate]), origin(up))
    multiplies = re.findall(r"mul\.f32\s+%\w+,\s*(%\w+),\s*(%\w+);", text)
    loaded = set(element) | {copy for copy, source in copies.items() if source in element}
    facts = dict(
        maximum_of_the_values=sorted(re.findall(r"abs\.f32\s+%\w+,\s*(%\w+);", text)) == sorted(values),
        each_value_encoded_once=sorted(r for pair in multiplies for r in pair if r in values) == sorted(values),
        operands_only_through_the_product=sum(1 for pair in multiplies for r in pair if r in loaded) == len(values),
    )
    return values, facts


@pytest.mark.cpu_only_test
@pytest.mark.host_only(100)
@pytest.mark.parametrize("arch, cc", (("sm_100a", (10, 0)), ("sm_103a", (10, 3)), ("sm_107a", (10, 7))))
def test_swiglu_source_rendering_pins_the_values_and_their_addresses(arch, cc, tmp_path):
    """Trace-compile the kernel of the gate / up source for a target on this box under the three launch arms and pin what the
    source adds to the convention.  ``sm_100a`` and ``sm_107a`` are the targets of the compute capabilities the source is
    served on; ``sm_103a`` is rendered to show that the kernel ASSEMBLES there, and the ``sm_103a`` and ``sm_107a`` renderings
    are the ``sm_100a`` text (the entry declines the source on a cc 10.3 part until its device tests have passed there).

    In EVERY rendering (``SWIGLU_PTX_PINS``): the default source's opcodes with FOUR 128-bit loads and, sixteen times each, the
    SiLU's ``ex2.approx.ftz.f32``, ``add.f32`` and ``div.approx.f32``, one ``cvt.rn.bf16.f32`` and its widening back; the only
    division is that approximate one, the constant of the exponential's argument is the bit pattern ``0xBFB8AA3B``, and no
    fused multiply-add, shuffle, barrier or shared-memory access appears; the thread count, the symbol and the four kernel
    parameters are the width's, with the source in the form text.  THE VALUES (``_swiglu_value_wiring``): value ``j`` of a
    block is the SiLU block on gate element ``j`` times up element ``j`` -- the element at the same position of the load 64
    columns behind -- rounded to bf16 ONCE; the block maximum is taken over those sixteen values and each is multiplied once
    more, by the encode scale; no loaded gate or up value reaches another multiply.  THE ADDRESSES (``_assert_addresses``),
    evaluated for every (row, block) of an 8192-row call: the four loads, which together read every sixteen bytes of a row of
    ``x`` once, and the default source's two stores.  THE DEPENDENT-LAUNCH SITES: the wait behind the scale's load and in
    front of the first of the four loads; the three arms differ ONLY in the ``griddepcontrol`` blocks."""
    msg = entry._dsl_error(cc, SWIGLU)
    if msg is not None:
        pytest.skip(msg)
    cells = list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS))
    row_ctas, threads = LAUNCH_OF_WIDTH[SWIGLU_WIDTH]
    spec = lambda arm: _spec(arm, "fake:" + SWIGLU, width=SWIGLU_WIDTH)  # noqa: E731
    compiler, kept, rejected = _render(tmp_path, arch, [spec(arm) for arm, _ in cells])
    assert not rejected, f"{arch}: the trace-compile was rejected: {rejected}"
    bodies = {}
    for arm, arm_id in cells:
        ptx_files = [f for f in kept.get(spec(arm), []) if f.endswith(".ptx")]
        assert len(ptx_files) == 1, f"{arch} {arm_id}: expected one PTX, kept {kept.get(spec(arm))}"
        ptx = Path(ptx_files[0]).read_text()
        ops = [tokens[0] for tokens in _statements(ptx)]
        wait, release = arm_id != "plain", arm_id == "wait-release"
        what = f"{arch} the gate / up source {arm_id} (compiler CUDA {compiler[0]}.{compiler[1]})"
        want = dict(SWIGLU_PTX_PINS, **{"griddepcontrol.wait": int(wait), "griddepcontrol.launch_dependents": int(release)})
        got = {op: ops.count(op) for op in want}
        assert got == want, f"{what}: " + ", ".join(f"{k} {got[k]} (want {want[k]})" for k in want if got[k] != want[k])
        stray = sorted({op for op in ops if op.startswith(tuple(p for p in PTX_ABSENT if p != "div.")) or (op.startswith("div.") and op != "div.approx.f32")})
        assert not stray, f"{what}: {stray}"
        assert sum(op.startswith("ld.global") for op in ops) == 5 and sum(op.startswith("st.global") for op in ops) == 2, f"{what}: another global access"
        assert ".shared" not in ptx and f".target {arch}" in ptx and f".reqntid {threads}, 1, 1" in ptx, what
        assert ptx.count("%ctaid.x") == 1 and ptx.count("%ctaid.y") == int(row_ctas > 1) and "%ctaid.z" not in ptx, f"{what}: the thread block's indices"
        assert (
            len(re.findall(_SILU_BLOCK, ptx)) == BLOCK and ptx.upper().count("BFB8AA3B") == BLOCK
        ), f"{what}: one SiLU block per element, its constant as bits"
        assert len(re.findall(r"^\s*\.param", ptx, re.M)) == 4, f"{what}: the kernel's parameters"
        symbol = re.search(r"\.entry\s+(\w+)", ptx).group(1)
        head = SYMBOL + str(_swiglu_cfg(arm))
        assert symbol.startswith(head + "_") and len(head) <= 100 and "_swiglu_" in head, f"{what}: the symbol {symbol[:120]} does not carry the form"
        values, facts = _swiglu_value_wiring(ptx)
        pairs = sorted(values.values())
        want_pairs = [((load, index), (load + 2, index)) for load in (0, 1) for index in range(BLOCK // 2)]
        assert pairs == want_pairs, f"{what}: the rounded products are not SiLU(gate element j) x up element j for the sixteen elements: {pairs}"
        assert all(facts.values()), f"{what}: {facts}"
        _assert_arm_sites(ops, ptx.splitlines(), wait, release, what)
        _assert_addresses(ptx, what, SWIGLU_WIDTH, SWIGLU)
        bodies[arm_id] = _body(ptx)
    for arm_id in ("wait", "wait-release"):
        assert _without_pdl_blocks(bodies[arm_id]) == _without_pdl_blocks(
            bodies["plain"]
        ), f"{arch}: the {arm_id} arm changes more than its griddepcontrol blocks"
    _RENDERED_BODIES[arch, SWIGLU_WIDTH, SWIGLU] = bodies
    reference = _RENDERED_BODIES.get(("sm_100a", SWIGLU_WIDTH, SWIGLU))
    if arch != "sm_100a" and reference is not None:
        assert bodies == reference, f"{arch}: the rendering of the gate / up source is not the sm_100a text"


@pytest.mark.cpu_only_test
def test_swiglu_wiring_reader_refuses_a_miswired_rendering():
    """The reader of the rendering cell on a text it must refuse: one element's worth of a gate / up rendering, written out, and
    five single changes of it -- the SiLU taken of the up value, the up value of another element, a second multiply of a
    loaded value, the block maximum over a loaded value, and a product that is not rounded to bf16 -- each of which loses the
    fact it breaks."""
    good = textwrap.dedent("""
        .entry k (
        ld.global.v4.b32 {%r1, %r2, %r3, %r4}, [%rd1];
        { .reg .b16 l, h; mov.b32 {l, h}, %r1; mov.b32 %r10, {0, l}; mov.b32 %r11, {0, h}; }
        ld.global.v4.b32 {%r5, %r6, %r7, %r8}, [%rd2];
        { .reg .b16 l, h; mov.b32 {l, h}, %r5; mov.b32 %r20, {0, l}; mov.b32 %r21, {0, h}; }
        mov.f32 %r30, %r10;
        { .reg .f32 t, e, d; mul.f32 t, %r30, 0fBFB8AA3B; ex2.approx.ftz.f32 e, t; add.f32 d, e, 0f3F800000; div.approx.f32 %r31, %r30, d; }
        mul.f32 %r40, %r20, %r31;
        cvt.rn.bf16.f32 %rs1, %r40;
        cvt.f32.bf16 %r50, %rs1;
        abs.f32 %r60, %r50;
        mul.f32 %r70, %r99, %r50;
        """)
    values, facts = _swiglu_value_wiring(good)
    assert values == {"%r50": ((0, 0), (1, 0))} and all(facts.values()), (values, facts)
    changes = {
        "the SiLU of the up value": ("mov.f32 %r30, %r10;", "mov.f32 %r30, %r20;", None),
        "the up value of another element": ("mul.f32 %r40, %r20, %r31;", "mul.f32 %r40, %r21, %r31;", None),
        "a second multiply of a loaded value": ("abs.f32 %r60, %r50;", "abs.f32 %r60, %r50;\nmul.f32 %r71, %r99, %r20;", "operands_only_through_the_product"),
        "the maximum over a loaded value": ("abs.f32 %r60, %r50;", "abs.f32 %r60, %r20;", "maximum_of_the_values"),
        "a product that is not rounded": ("cvt.rn.bf16.f32 %rs1, %r40;\ncvt.f32.bf16 %r50, %rs1;", "mov.f32 %r50, %r40;", "maximum_of_the_values"),
    }
    for name, (old, new, fact) in changes.items():
        assert good.count(old) == 1, name
        values, facts = _swiglu_value_wiring(good.replace(old, new))
        if fact is None:
            assert values != {"%r50": ((0, 0), (1, 0))}, f"{name}: the reader still reports gate element 0 times up element 0"
        else:
            assert not facts[fact], f"{name}: the reader keeps {fact}: {facts}"


@pytest.mark.parametrize("rows", (1, kcfg.MAX_ROWS), ids=lambda rows: f"rows{rows}")
def test_swiglu_source_entry_binding_compiles_the_pinned_rendering(rows, tmp_path):
    """The launch arguments the ENTRY builds for the gate / up source from CUDA tensors -- ``x`` of ``2 x width`` columns, of 1
    row and of 8192 rows -- compile to the PTX text of the fake-tensor rendering pinned above, byte for byte.  Compile-only, for
    ``sm_100a``: any CUDA device serves; nothing is launched."""
    if not torch.cuda.is_available():
        pytest.skip("a CUDA device is required to build the entry's launch arguments (any compute capability: the cell compiles, never launches)")
    msg = entry._dsl_error((10, 0), SWIGLU)
    if msg is not None:
        pytest.skip(msg)
    arm, texts = (True, None), []
    # one fresh process per rendering: inside one process the DSL serves the second binding from its own compile cache and keeps no file
    for tag, spec in (("fake", _spec(arm, "fake:" + SWIGLU, width=SWIGLU_WIDTH)), ("bind", _spec(arm, "bind:" + SWIGLU, rows, SWIGLU_WIDTH))):
        sub = tmp_path / tag
        sub.mkdir()
        _, kept, rejected = _render(sub, "sm_100a", [spec])
        assert not rejected, rejected
        ptx_files = [f for f in kept.get(spec, []) if f.endswith(".ptx")]
        assert len(ptx_files) == 1, f"{spec}: expected one PTX, kept {kept.get(spec)}"
        texts.append(Path(ptx_files[0]).read_text())
    assert texts[1] == texts[0], f"the entry's launch arguments ({rows} rows) compile to another kernel than the pinned rendering of the gate / up source"


# ---------------------------------------------------------------------------------------------------------------------------
# the gate / up source: device
# ---------------------------------------------------------------------------------------------------------------------------
def _swiglu_entry(dev, arm=(None, None)):
    """One entry of the gate / up source per (device, launch arm) for the cells that only launch."""
    key = (str(dev), arm, SWIGLU_WIDTH, SWIGLU)
    if key not in _ENTRIES:
        _ENTRIES[key] = make_entry(dev, arm, SWIGLU_WIDTH, SWIGLU)
    return _ENTRIES[key]


@pytest.mark.parametrize("rows", SWIGLU_ROWS, ids=lambda rows: f"rows{rows}")
def test_swiglu_source_matches_the_reference(rows):
    """The gate / up source at 1, 65, 128 and 8192 rows (a row alone, the first row behind 64, one whole scale band, the row
    ceiling: the last element of ``x`` a served call reads), seeded gate and up values on both sides of the SiLU's identity
    threshold, the wait + release arm, entry-owned outputs, under the non-power-of-two plain scale.  The call is held to the
    reference of the values (``assert_swiglu_reference``: the one rounding of ``silu(gate) x up`` in fp64, either neighbour
    where the product sits within the stated bound of a rounding midpoint) slab by slab of 512 rows: every block scale the
    byte of the definition, every code inside the two-code bracket, the padded rows zero.  Then the same operands 512 rows
    per call write the bytes of the one call: the row count moved nothing.  The counts of undecided values and of two-code
    elements are one line of the run's "measured" section."""
    dev = _device_or_skip(SWIGLU_WIDTH, SWIGLU)
    import frost_routing

    k = _swiglu_entry(dev, (True, None))
    assert k.launch_shape_for(rows) == ((rows, 2, 1), (SWIGLU_WIDTH // BLOCK // 2, 1, 1), 0)
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    x, gate, up = make_swiglu_x(rows, dev, seed=23 + rows)
    assert tuple(x.shape) == (rows, SWIGLU_COLUMNS)
    whole = _snap(k, x, scale)
    assert tuple(whole["codes"].shape) == (rows, SWIGLU_WIDTH // 2) and tuple(whole["scales"].shape) == (scale_rows(rows), SWIGLU_BLOCKS)
    undecided = two = 0
    for begin in range(0, rows, WIDE_SLAB_ROWS):
        end = min(rows, begin + WIDE_SLAB_ROWS)
        bands = whole["scales"][begin : begin + scale_rows(end - begin)]
        label = f"the gate / up source, rows {begin} .. {end - 1} of ONE call of {rows} rows"
        counts = assert_swiglu_reference(whole["codes"][begin:end], bands, gate[begin:end], up[begin:end], scale, label=label)
        undecided, two = undecided + counts[0], two + counts[1]
    if rows > WIDE_SLAB_ROWS:
        pieces = [_snap(k, x[b : b + WIDE_SLAB_ROWS], scale) for b in range(0, rows, WIDE_SLAB_ROWS)]
        assert torch.equal(torch.cat([piece["codes"] for piece in pieces]), whole["codes"]), f"the codes of ONE call of {rows} rows against {len(pieces)} calls"
        chunked = torch.cat([scale_bytes_of_rows(piece["scales"], piece["codes"].shape[0], SWIGLU_WIDTH) for piece in pieces])
        assert torch.equal(chunked, scale_bytes_of_rows(whole["scales"], rows, SWIGLU_WIDTH)), f"the block scales of ONE call of {rows} rows"
    assert len(k.compiled) == 1, "one compiled kernel served every row count of the source"
    frost_routing.measured(
        f"FP4 row quantization, the gate / up source at {rows} rows",
        f"{undecided} of {rows * SWIGLU_WIDTH} values within the bound of a bf16 rounding midpoint (either neighbour); {two} elements have a two-code bracket; 0 outside",
    )


def test_swiglu_source_writes_the_default_sources_bytes_on_exact_values():
    """Where ``bf16(silu(gate) x up)`` is KNOWN on the host, the gate / up source writes the bytes the default source writes on
    those values -- raw bytes, the two kernels of this entry on one device, under every launch arm -- and both are held to
    the reference.  Three operand sets: the exact case of the gate / up entry's suite (64 rows: gates 0 or at least 32,
    every product a bf16 value, seven channels of every block ON a midpoint of the code grid, every block scale a power of
    two: ONE code per element, the even code on a tie) and the five exact rows of ``swiglu_exact_case`` under a power-of-two
    and under the non-power-of-two scale -- products that are exact TIES of the one rounding to bf16 (the even neighbour,
    below and above), every bf16 gate from the identity threshold up, zero gates of both signs, gates so negative that the
    SiLU is ``-0``, and ``2^127`` and the largest finite bf16 value as products of ``2^64``-sized factors."""
    dev = _device_or_skip(SWIGLU_WIDTH, SWIGLU)
    _device_or_skip(SWIGLU_WIDTH)  # the comparison launches the default source at the width
    tie, exact = gate_up_tie_case(64), swiglu_exact_case()
    cases = {"the gate / up entry's exact ties": (tie["gate"], tie["up"], tie["v"], GATE_UP_SCALE_BITS)}
    for bits in (GATE_UP_SCALE_BITS, ODD_SCALE_BITS):
        cases[f"the exact rows under {scale_id(bits)}"] = (exact["gate"], exact["up"], exact["v"], bits)
    for name, (gate, up, v, bits) in cases.items():
        scale, rows = scale_tensor(bits, dev), v.shape[0]
        x = interleave_gate_up(gate, up).to(dev)
        for arm, arm_id in zip(LAUNCH_ARMS, LAUNCH_ARM_IDS):
            want = _snap(_entry(dev, arm, SWIGLU_WIDTH), v.to(dev), scale, **_outs(rows, dev, width=SWIGLU_WIDTH))
            got = _snap(_swiglu_entry(dev, arm), x, scale, **_outs(rows, dev, width=SWIGLU_WIDTH))
            _assert_same(got, want, f"{name}, {arm_id}: the gate / up source against the default source on bf16(silu(gate) x up)")
            assert_reference(got["codes"], got["scales"], v, scale, label=name)
            stored = scale_bytes_of_rows(got["scales"], rows, SWIGLU_WIDTH)
            codes = unpack_e2m1(got["codes"].cpu())
            if v is tie["v"]:
                assert bool(exact_blocks(stored, scale).all()), "every block of the tie case is exact: one code per element"
                assert torch.equal(codes, exact_codes(v, stored, scale)), "the codes of the tie case"
                assert set((codes[:, tie["ties"]] & 7).unique().tolist()) == {0, 2, 4, 6}, "a tie of the code grid rounds to the even code"
                continue
            zero, far, largest = (SWIGLU_EXACT_ROWS[row] for row in ("zero_gates", "far_negative", "largest"))
            assert bool((stored[[zero, far]] == 0).all()), "a block of zero values has scale byte 0"
            assert codes[zero, :4].tolist() == [0, 8, 8, 0], "a zero gate: a zero of the up value's sign, flipped under a negative zero gate"
            assert codes[far, :4].tolist() == [8, 0, 8, 0], "a far-negative gate: a zero of the sign opposite to the up value's"
            assert set(codes[[zero, far]].reshape(-1).tolist()) == {0, 8}
            assert bool((stored[largest] == 0x7E).all()), "2^127 and the largest finite bf16 value saturate the block scale"
            assert codes[largest].reshape(-1, BLOCK).unique(dim=0).tolist() == [[7, 15] + [0] * (BLOCK - 2)], "they encode at +-6 beside zeros"


def test_swiglu_source_blocks_with_a_value_that_is_not_finite_touch_only_their_block():
    """A block of the gate / up source one of whose sixteen values ``bf16(silu(gate) x up)`` is not finite is outside the
    contract: that block's codes and scale are unspecified.  EVERY other block of the row and every other row writes the
    bytes of a run without it, and that run is held to the reference.  The operands that make such a value, each in a block
    of its own in both thread blocks of a row: a NaN gate, a NaN up value, a gate of either infinity, an infinite up value, a
    whole block of NaN gates -- and FINITE operands whose product leaves the bf16 range: ``2^64 x 2^64`` (an infinity in fp32
    already) and ``181/128 x 2^64`` times ``181/128 x 2^63`` (finite in fp32, at or above ``(2 - 2^-8) x 2^127``: an infinity
    after the one rounding to bf16; the host states both).  What the affected blocks hold is one line of the run's "measured"
    section, never an assertion."""
    dev = _device_or_skip(SWIGLU_WIDTH, SWIGLU)
    import frost_routing

    rows, nan, inf, big = 4, float("nan"), float("inf"), 181.0 / 128.0
    gate, up = make_gate_up(rows, "cpu", seed=79)
    marks = {  # (row, block): (what, the position in the block, the gate value or None, the up value or None)
        (0, 5): ("a NaN gate", 3, nan, None),
        (0, 543): ("a NaN up value", 15, None, nan),
        (1, 544): ("a +infinity gate", 0, inf, None),
        (1, 1087): ("a -infinity gate", 7, -inf, None),
        (2, 100): ("a -infinity up value", 8, None, -inf),
        (2, 700): ("finite operands: 2^64 x 2^64", 1, 2.0**64, 2.0**64),
        (3, 271): ("finite operands: 181/128 x 2^64 times 181/128 x 2^63", 12, big * 2.0**64, big * 2.0**63),
        (3, 816): ("a block of NaN gates", None, nan, None),
    }
    dirty_gate, dirty_up = gate.clone(), up.clone()
    for (row, block), (_, position, gate_value, up_value) in marks.items():
        channels = slice(block * BLOCK, (block + 1) * BLOCK) if position is None else block * BLOCK + position
        if gate_value is not None:
            dirty_gate[row, channels] = gate_value
        if up_value is not None:
            dirty_up[row, channels] = up_value
    finite_pairs = torch.tensor([[2.0**64, 2.0**64], [big * 2.0**64, big * 2.0**63], [2.0**64, 2.0**63]], dtype=torch.float64)
    assert bool(torch.isfinite(finite_pairs.float().bfloat16().float()).all()) and bool((finite_pairs.float().bfloat16().double() == finite_pairs).all())
    products = finite_pairs[:, 0] * finite_pairs[:, 1]
    assert torch.isfinite(products.float()).tolist() == [False, True, True], "the second product is finite in fp32"
    assert torch.isfinite(bf16_round_once(products).float()).tolist() == [False, False, True], "and is an infinity after the one rounding to bf16"
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    k = _swiglu_entry(dev)
    want = _snap(k, interleave_gate_up(gate, up).to(dev), scale)
    assert_swiglu_reference(want["codes"], want["scales"], gate, up, scale, label="the run without a non-finite value")
    got = _snap(k, interleave_gate_up(dirty_gate, dirty_up).to(dev), scale)
    affected = torch.zeros(rows, SWIGLU_BLOCKS, dtype=torch.bool)
    for row, block in marks:
        affected[row, block] = True
    code_blocks = lambda t: t["codes"].cpu().reshape(rows, SWIGLU_BLOCKS, BLOCK // 2)  # noqa: E731
    assert torch.equal(code_blocks(got)[~affected], code_blocks(want)[~affected]), "a block whose sixteen values are finite changed its codes"
    got_scales, want_scales = scale_bytes_of_rows(got["scales"], rows, SWIGLU_WIDTH), scale_bytes_of_rows(want["scales"], rows, SWIGLU_WIDTH)
    assert torch.equal(got_scales[~affected], want_scales[~affected]), "a block whose sixteen values are finite changed its scale"
    seen = "; ".join(
        f"({row}, {block}) {what}: scale {int(got_scales[row, block]):#04x}, codes {code_blocks(got)[row, block].tolist()}"
        for (row, block), (what, _, _, _) in marks.items()
    )
    frost_routing.measured(
        "FP4 row quantization, the gate / up source, blocks with a value that is not finite (unspecified by contract; reported, not asserted)", seen
    )


@pytest.mark.parametrize("rows", (1, 17, 160))
def test_swiglu_source_arms_write_the_plain_launchs_bytes(rows):
    """The launch arms of the gate / up source (wait; wait + release) against its plain launch: identical bytes, behind a torch
    copy on the same stream that rewrites ``x`` right before the launch; the plain launch is held to the reference."""
    dev = _device_or_skip(SWIGLU_WIDTH, SWIGLU)
    x, gate, up = make_swiglu_x(rows, dev, seed=53 + rows)
    stale = make_swiglu_x(rows, dev, seed=54 + rows)[0]
    for bits in (ODD_SCALE_BITS, CONSTRUCTED_SCALE_BITS[1]):
        scale = scale_tensor(bits, dev)
        base = _snap(_swiglu_entry(dev), x, scale)
        assert_swiglu_reference(base["codes"], base["scales"], gate, up, scale, label=f"the plain launch, rows {rows} {scale_id(bits)}")
        for arm, arm_id in zip(LAUNCH_ARMS[1:], LAUNCH_ARM_IDS[1:]):
            k = _swiglu_entry(dev, arm)
            operand = stale.clone()
            k(operand, scale)  # warm (compile outside the compared sequence), on the stale values
            operand.copy_(x)  # a stream predecessor that writes the operand: an ordinary copy, complete before this launch starts
            _assert_same(_snap(k, operand, scale), base, f"the gate / up source, {arm_id} rows {rows} {scale_id(bits)}")


@pytest.mark.parametrize("arm, arm_id", list(zip(LAUNCH_ARMS, LAUNCH_ARM_IDS)), ids=LAUNCH_ARM_IDS)
def test_swiglu_source_launch_facts_equal_the_profilers_record_of_a_launch(arm, arm_id):
    """One call of the gate / up source is ONE kernel launch whose profiler record equals the entry's launch facts: the
    kernel's name carries the form's text -- the width, the source, the launch arm -- directly behind the kernel's name, and
    grid, block and shared memory (zero) are those of the width."""
    dev = _device_or_skip(SWIGLU_WIDTH, SWIGLU)
    rows = 6
    k = make_entry(dev, arm, SWIGLU_WIDTH, SWIGLU)
    assert k.kernel_symbols_for(rows) == (), "nothing is compiled yet"
    assert k.launch_shape_for(rows) == ((rows, 2, 1), (SWIGLU_WIDTH // BLOCK // 2, 1, 1), 0)
    x = make_swiglu_x(rows, dev, seed=96)[0]
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    record = assert_facts_equal_the_launch(k, lambda: k(x, scale), rows)
    head = SYMBOL + str(k.cfg)
    assert record.name.startswith(head + "_") and "_swiglu_" in head and len(head) <= 100, record.name
    assert k.kernel_symbols_for(rows) == (record.name,) == k.kernel_symbols_for(kcfg.MAX_ROWS), "one compiled kernel answers every row count"
    assert k.form_for(rows) == asdict(k.cfg) and k.form_for(rows)["SOURCE"] == SWIGLU


def test_swiglu_source_declines_by_name_on_a_part_it_is_not_listed_for():
    """The device half of the source's accept / reject pair, on a cc 10.x part OUTSIDE the source's list: the gate / up source
    declines by name in ``compile()``, ``compile(rows)`` and the first call, which launches nothing (the caller's outputs keep
    their sentinel) and builds and allocates nothing; where the part serves the default source at the width, that source
    still launches there and is held to the reference.  On a listed part the pair's accept half is every device cell of the
    source and its reject half has no device to run on: a skip that says so."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    dev = torch.device("cuda", torch.cuda.current_device())
    cc = torch.cuda.get_device_capability(dev)
    if not entry.cc_supported(cc):
        pytest.skip(f"the FP4 row quantization decode step serves cc 10.x; this device is {cc[0]}.{cc[1]}")
    text = entry.source_cc_error(SWIGLU, cc)
    if text is None:
        pytest.skip(f"cc {cc[0]}.{cc[1]} is on the list of the gate / up source: the decline needs a cc 10.x part that is not")
    if entry._dsl_error(cc) is not None:
        pytest.skip(entry._dsl_error(cc))
    scale = scale_tensor(ODD_SCALE_BITS, dev)
    k = make_entry(dev, width=SWIGLU_WIDTH, source=SWIGLU)
    for rows in (None, 3):
        with pytest.raises(NotImplementedError, match=re.escape(text) + "$"):
            k.compile(rows)
    x = make_swiglu_x(3, dev, seed=7)[0]
    sentinel = _outs(3, dev, codes_fill=0x77, scales_fill=0x77, width=SWIGLU_WIDTH)
    with pytest.raises(NotImplementedError, match=re.escape(text) + "$"):
        k(x, scale, **sentinel)
    torch.cuda.synchronize()
    assert bool((sentinel["codes"] == 0x77).all()) and bool((sentinel["scales"].view(U8) == 0x77).all()), "a declined call launches nothing"
    assert not k.compiled and not k.buffers, "a declined compile builds and allocates nothing"
    if entry.width_cc_error(SWIGLU_WIDTH, cc) is None:
        wide = make_operands(3, dev, seed=6, width=SWIGLU_WIDTH)
        got = _snap(_entry(dev, width=SWIGLU_WIDTH), wide, scale)
        assert_reference(got["codes"], got["scales"], wide, scale, label="the default source on a part that declines the gate / up source")
