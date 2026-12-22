# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The FP8 split-K projection for decode rows (``cudnn.Fp8ProjectionDecode``).  Host: the config's ledgers and derived constants (the
shared-memory mirror, the barrier counts, the tensor-memory ledger), the measured pick and its structural separation from the numerics,
the pick of the classes run as written (their table rows on every part, the late tensor-memory release, the wave counts as numbers),
the splits each geometry is served at, the text a rendering carries in its kernel symbol, the typed declines of the host entry (CPU
tensors), the DSL gate, the plan-time compile key and the lazy exports; for the per-channel-row scale form its five classes and
their explicit splits, the pair's typed declines by operand name, the overlap check of the two scale vectors against ``out``, the
declines of an early tensor-memory release and of the 128-row weight tile at a split above one, the scale slots a call hands the
compiled entry, and the set-up of the edge-scale cell (its operands hold every case the cell names).  On a cc 10.x device:
the entry against an fp64 reference of the E4M3 operands under a per-element bound, exact-integer cells byte for byte against the host,
the edge rows (zeros, NaN, overflow), the output rows it must not touch, every performance arm bitwise with the default, a row alone
against the same row in a batch, CUDA-graph replay, the warm call (a cache hit that reads nothing to the host and allocates nothing),
the launch matrix in child processes with a stage-aware deadline (one per group of classes; both tensor-memory release orders of the
classes run as written), a warm stress with byte references, and the warm stress behind this GPU's positive control for the classes
run as written.  The per-channel-row classes enter every one of those cells with a scale per weight row and per activation row, and
have cells of their own where the kernel's arithmetic is exact: the host's fp32 bytes in the kernel's order for arbitrary and for
edge scales, the association of the two multiplies, constant scales against the per-tensor entry, a scale buffer longer than the
rows, and a dependent launch behind a predecessor that writes the row scales late.  A child interpreter runs the source overlay of
this process and reports the files it loaded; the parent compares them with its own.
The operand builders, the reference and the device gate live in ``fp8_projection_decode_utils.py`` beside this module; replay, batch
invariance per row count, the pick's byte neutrality and the goldens live in ``test_fp8_projection_decode_determinism.py``."""

import ast
import contextlib
import importlib
import inspect
import json
import subprocess
import sys
import types
import warnings
from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from fp8_projection_decode_utils import (  # noqa: E402  (the operand builders, the reference and the device gate)
    CHANNEL_ROW_CLASSES,
    CLASSES,
    E4M3,
    G_5K,
    G_10K,
    G_14K,
    G_16K,
    G_17K,
    G_34K,
    G_IN,
    G_OUT,
    MAX_CODE,
    NAN_CODE,
    PER_CHANNEL_ROW,
    PER_TENSOR_CLASSES,
    SM100_READING,
    arm_cells,
    assert_same_bytes,
    assert_same_bytes_nan_by_position,
    association_scales,
    build,
    cid,
    class_arm,
    constant_scale,
    device_or_skip,
    edge_scale_operands,
    error_over_bound,
    error_over_reference,
    from_codes,
    host_bytes,
    integer_operands,
    launch,
    make_operands,
    new_out,
    per_channel_row,
    raw,
    scale_of,
    take_rows,
    takes,
    weight_tiles,
)

from cudnn.frost import init_order  # noqa: E402
from cudnn.gemm.frost.projection_decode import fp8_projection_decode as entry  # noqa: E402
from cudnn.gemm.frost.projection_decode.kernel import fp8_projection_decode_config as kcfg  # noqa: E402
from init_order_schedules import (  # noqa: E402, F401  (settled_records is a fixture)
    deterministic_fill,
    on_device,
    park,
    pooled,
    settled_records,
    spans_of,
    stand_ins,
    warm_fills,
)
from launch_records import assert_facts_equal_the_launch  # noqa: E402

# ``no_workspace_shim``: this directory's conftest wraps the GEMM engine's MoE plans for every test unless a test opts out, which would
# import the engine's compilers (and the DSL) into tests of an entry that never touches the engine.
pytestmark = [pytest.mark.L0, pytest.mark.no_workspace_shim]

Form, Numerics, Geometry = kcfg.Form, kcfg.Numerics, kcfg.Geometry
C_IN4, C_IN2, C_OUT2 = CLASSES[:3]  # the one-wave classes (a measured pick each)
C_5K4, C_5K2, C_16K1, C_14K1 = CLASSES[3:7]  # the per-tensor classes run as written
C_10K2R, C_14K1R, C_5K2R, C_34K4R, C_17K2R = CLASSES[7:]  # the per-channel-row classes, run as written too
AS_WRITTEN = CLASSES[3:7]  # per-tensor
ALL_AS_WRITTEN = CLASSES[3:]  # both scale forms
EDGE_SCALE_CLASSES = (C_5K2R, C_14K1R)  # the edge-scale cell and its host twin: a split-2 class and the split-1 class


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the config
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.cpu_only_test
def test_geometry_validates_and_holds_plain_ints():
    g = Geometry(True + 4607, 8192)
    assert (g.OUT_FEATURES, g.IN_FEATURES, g.K_TILES) == (4608, 8192, 64) and type(g.OUT_FEATURES) is int
    assert g.describe() == "out features 4608, in features 8192" and G_OUT.K_TILES == 16
    for bad in ((0, 8192), (4608, -1), (4608.5, 8192), (True, 8192)):
        with pytest.raises(ValueError, match="positive int"):
            Geometry(*bad)


@pytest.mark.cpu_only_test
def test_split_k_for_is_a_function_of_the_geometry_alone():
    assert kcfg.split_k_for(G_IN) == 4 and kcfg.split_k_for(G_OUT) == 2
    assert list(inspect.signature(kcfg.split_k_for).parameters) == ["geometry"], "the default split may read nothing but the geometry"
    assert kcfg.split_k_for(Geometry(64, 128)) == 1  # one K tile: no slice of eight
    # the default follows the K tiles alone, so it is not a served class at every geometry: an explicit split_k builds those entries
    assert [kcfg.split_k_for(g) for g in (G_5K, G_16K, G_14K)] == [4, 4, 4]


# (class, first row, last row) -> (MMA_M, STAGES, token tile, TMEM_COLS, footprint B, CTAs, CTAs per SM); measured on compute capability 10.3
PICK_TABLE = {
    (C_IN4, 1, 4): (64, 11, 8, 32, 107904, 288, 2),
    (C_IN4, 5, 8): (64, 7, 8, 32, 71040, 288, 3),
    (C_IN4, 9, 16): (64, 7, 16, 32, 84352, 288, 2),
    (C_IN4, 17, 32): (64, 7, 32, 32, 110976, 288, 2),
    (C_IN2, 1, 8): (64, 8, 8, 32, 76160, 144, 3),
    (C_IN2, 9, 16): (64, 8, 16, 32, 86400, 144, 2),
    (C_IN2, 17, 32): (64, 8, 32, 32, 106880, 144, 2),
    (C_OUT2, 1, 8): (64, 8, 8, 32, 76160, 256, 3),
    (C_OUT2, 9, 16): (64, 8, 16, 32, 86400, 256, 2),
    (C_OUT2, 17, 32): (64, 8, 32, 32, 106880, 256, 2),
}


@pytest.mark.cpu_only_test
def test_pick_is_the_measured_table_at_one_wave():
    """Every served class x rows 1 .. 32 on the cc 10.3 readings: the form, its footprint in bytes, the grid and the co-residency."""
    seen = 0
    for (numerics, lo, hi), want in PICK_TABLE.items():
        for rows in range(lo, hi + 1):
            form = kcfg.pick(numerics, rows, **SM100_READING)
            cfg = kcfg.resolve_form(
                numerics, rows, form, kcfg.part_readings(SM100_READING["smem_per_sm"], SM100_READING["smem_optin"], SM100_READING["sm_count"])
            )
            kcfg.validate_cfg(cfg)
            got = (cfg.MMA_M, cfg.STAGES, cfg.TOKEN_TILE, cfg.TMEM_COLS, cfg.SMEM_BYTES, cfg.CTAS, cfg.SMEM_RESIDENT)
            assert got == want, (cid(numerics), rows, got)
            assert cfg.RUNNING == cfg.SMEM_RESIDENT and cfg.WAVES == 1 and cfg.SMEM_RESIDENT * cfg.TMEM_COLS <= 512
            seen += 1
    assert seen == 3 * 32


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("sm_count", (148, 212))
def test_pick_model_keeps_one_wave_on_other_sm_counts(sm_count):
    """The co-residency MODEL (slots = SMs x CTAs per SM) on the other SM100-class SM counts: the same forms, still one wave.  A slot count,
    not a placement: where a cluster of slices may sit on a part is not modelled here."""
    for numerics in (c for c in CLASSES if c in kcfg.ONE_WAVE_CLASSES):
        for rows in range(1, 33):
            form = kcfg.pick(numerics, rows, sm_count, SM100_READING["smem_per_sm"], SM100_READING["smem_optin"])
            cfg = kcfg.resolve_form(numerics, rows, form, kcfg.part_readings(SM100_READING["smem_per_sm"], SM100_READING["smem_optin"], sm_count))
            assert cfg.WAVES == 1 and form == kcfg.pick(numerics, rows, **SM100_READING), (cid(numerics), rows)


# (class, first row, last row) -> (MMA_M, STAGES, token tile, TMEM_COLS, footprint B, CTAs, CTAs per SM, waves on 148 / 152 / 212 SMs).
# The rows of the classes run as written: not measured with this entry; the wave counts are the slot-count model of the config.
AS_WRITTEN_TABLE = {
    (C_5K4, 1, 8): (64, 7, 8, 32, 71040, 320, 3, (1, 1, 1)),
    (C_5K4, 9, 16): (64, 7, 16, 32, 84352, 320, 2, (2, 2, 1)),
    (C_5K4, 17, 32): (64, 7, 32, 32, 110976, 320, 2, (2, 2, 1)),
    (C_5K2, 1, 8): (64, 11, 8, 32, 103808, 160, 2, (1, 1, 1)),
    (C_5K2, 9, 16): (64, 11, 16, 32, 117120, 160, 1, (2, 2, 1)),
    (C_5K2, 17, 32): (64, 11, 32, 32, 143744, 160, 1, (2, 2, 1)),
    (C_16K1, 1, 8): (128, 8, 8, 32, 139520, 128, 1, (1, 1, 1)),
    (C_16K1, 9, 16): (128, 8, 16, 32, 147712, 128, 1, (1, 1, 1)),
    (C_16K1, 17, 32): (128, 8, 32, 32, 164096, 128, 1, (1, 1, 1)),
    (C_14K1, 1, 8): (128, 8, 8, 32, 139520, 112, 1, (1, 1, 1)),
    (C_14K1, 9, 16): (128, 8, 16, 32, 147712, 112, 1, (1, 1, 1)),
    (C_14K1, 17, 32): (128, 8, 32, 32, 164096, 112, 1, (1, 1, 1)),
    # the per-channel-row scale form: (34816, 5120) split 4 takes four to eight waves at every row count
    (C_10K2R, 1, 8): (64, 11, 8, 32, 103808, 160, 2, (1, 1, 1)),
    (C_10K2R, 9, 16): (64, 11, 16, 32, 117120, 160, 1, (2, 2, 1)),
    (C_10K2R, 17, 32): (64, 11, 32, 32, 143744, 160, 1, (2, 2, 1)),
    (C_14K1R, 1, 8): (128, 8, 8, 32, 139520, 112, 1, (1, 1, 1)),
    (C_14K1R, 9, 16): (128, 8, 16, 32, 147712, 112, 1, (1, 1, 1)),
    (C_14K1R, 17, 32): (128, 8, 32, 32, 164096, 112, 1, (1, 1, 1)),
    (C_5K2R, 1, 8): (64, 11, 8, 32, 103808, 160, 2, (1, 1, 1)),
    (C_5K2R, 9, 16): (64, 11, 16, 32, 117120, 160, 1, (2, 2, 1)),
    (C_5K2R, 17, 32): (64, 11, 32, 32, 143744, 160, 1, (2, 2, 1)),
    (C_34K4R, 1, 8): (64, 7, 8, 32, 71040, 2176, 3, (5, 5, 4)),
    (C_34K4R, 9, 16): (64, 7, 16, 32, 84352, 2176, 2, (8, 8, 6)),
    (C_34K4R, 17, 32): (64, 7, 32, 32, 110976, 2176, 2, (8, 8, 6)),
    (C_17K2R, 1, 8): (64, 11, 8, 32, 103808, 160, 2, (1, 1, 1)),
    (C_17K2R, 9, 16): (64, 11, 16, 32, 117120, 160, 1, (2, 2, 1)),
    (C_17K2R, 17, 32): (64, 11, 32, 32, 143744, 160, 1, (2, 2, 1)),
}


@pytest.mark.cpu_only_test
def test_pick_of_the_classes_run_as_written_is_the_table_row_on_every_part():
    """Every class outside ``ONE_WAVE_CLASSES`` x rows 1 .. 32: the pick is the table row on 64, 148, 152 and 212 SMs alike (the form
    does not follow the SM count), with 32 tensor-memory columns and the late tensor-memory release; its footprint, grid, co-residency
    and the number of waves the slot-count model gives on three SM counts are pinned as numbers -- two waves where the model says two,
    up to eight at the widest class.  Both scale forms: the five per-channel-row classes are run as written too."""
    assert kcfg.ONE_WAVE_CLASSES == {C_IN4, C_IN2, C_OUT2} and kcfg.HOLD_TMEM_CLASSES == set(ALL_AS_WRITTEN)
    assert kcfg.ONE_WAVE_CLASSES | kcfg.HOLD_TMEM_CLASSES == set(kcfg.SERVED_CLASSES) and set(kcfg.PICKS) == set(kcfg.SERVED_CLASSES)
    per_sm, optin = SM100_READING["smem_per_sm"], SM100_READING["smem_optin"]
    seen = 0
    for (numerics, lo, hi), want in AS_WRITTEN_TABLE.items():
        for rows in range(lo, hi + 1):
            forms = {sm_count: kcfg.pick(numerics, rows, sm_count, per_sm, optin) for sm_count in (64, 148, 152, 212)}
            assert len(set(forms.values())) == 1, (cid(numerics), rows, forms)
            form = forms[152]
            assert form == Form(MMA_M=want[0], STAGES=want[1], TMEM_COLS=want[3], HOLD_TMEM=True), (cid(numerics), rows, form)
            waves = []
            for sm_count in (148, 152, 212):
                cfg = kcfg.resolve_form(numerics, rows, form, kcfg.part_readings(per_sm, optin, sm_count))
                kcfg.validate_cfg(cfg)
                waves.append(cfg.WAVES)
            got = (cfg.MMA_M, cfg.STAGES, cfg.TOKEN_TILE, cfg.TMEM_COLS, cfg.SMEM_BYTES, cfg.CTAS, cfg.SMEM_RESIDENT, tuple(waves))
            assert got == want, (cid(numerics), rows, got)
            assert cfg.RUNNING == cfg.SMEM_RESIDENT and cfg.SMEM_RESIDENT * cfg.TMEM_COLS <= 512 and cfg.STAGES < cfg.K_TILES_PER_SLICE
            seen += 1
    assert seen == len(ALL_AS_WRITTEN) * 32
    # the one-wave classes keep the early release in their pick: the same Form as before the other classes were served
    assert all(not kcfg.pick(numerics, rows, **SM100_READING).HOLD_TMEM for numerics in kcfg.ONE_WAVE_CLASSES for rows in range(1, 33))


@pytest.mark.cpu_only_test
def test_pick_of_a_class_run_as_written_is_lowered_only_to_fit_the_part():
    """A modelled part with 100 KB per SM and a 99 KB per-CTA opt-in: a row that fits is returned as written although its grid takes
    more than one wave; a row that does not fit is lowered until the footprint fits, never further; a part whose opt-in cannot hold
    one stage is the typed decline of a part."""
    small = dict(sm_count=152, smem_per_sm=100 * 1024, smem_optin=99 * 1024)
    part = kcfg.part_readings(small["smem_per_sm"], small["smem_optin"], small["sm_count"])
    form = kcfg.pick(C_5K4, 1, **small)  # 71,040 B fits: seven stages, one CTA per SM here, three waves
    cfg = kcfg.resolve_form(C_5K4, 1, form, part)
    assert (form.STAGES, cfg.SMEM_RESIDENT, cfg.WAVES) == (7, 1, 3) and form.HOLD_TMEM
    for numerics, rows in ((C_5K4, 32), (C_5K2, 1), (C_16K1, 1), (C_14K1, 32)):
        form = kcfg.pick(numerics, rows, **small)
        cfg = kcfg.resolve_form(numerics, rows, form, part)
        deeper = kcfg.resolve_form(numerics, rows, replace(form, STAGES=form.STAGES + 1), part)
        assert form.STAGES < kcfg.pick(numerics, rows, **SM100_READING).STAGES and form.HOLD_TMEM, (cid(numerics), rows)
        assert cfg.SMEM_BYTES <= small["smem_optin"] < deeper.SMEM_BYTES, (cid(numerics), rows, cfg.SMEM_BYTES, deeper.SMEM_BYTES)
        kcfg.validate_cfg(cfg)
    with pytest.raises(NotImplementedError, match="opt-in"):
        kcfg.pick(C_16K1, 1, sm_count=152, smem_per_sm=16 * 1024, smem_optin=15 * 1024)


@pytest.mark.cpu_only_test
def test_pick_lowers_the_stages_on_a_part_that_cannot_hold_them():
    """A modelled part with 100 KB per SM and per CTA: the pick walks the ring depth down until the grid fits one wave or one stage is
    left; a part whose opt-in cannot hold one stage is the typed decline of a part."""
    small = dict(sm_count=152, smem_per_sm=100 * 1024, smem_optin=99 * 1024)
    form = kcfg.pick(C_IN4, 1, **small)
    cfg = kcfg.resolve_form(C_IN4, 1, form, kcfg.part_readings(small["smem_per_sm"], small["smem_optin"], small["sm_count"]))
    assert form.STAGES < 11 and cfg.SMEM_BYTES <= small["smem_optin"] and cfg.WAVES == 1 and cfg.SMEM_RESIDENT == 2
    form = kcfg.pick(C_IN4, 32, **small)
    cfg = kcfg.resolve_form(C_IN4, 32, form, kcfg.part_readings(small["smem_per_sm"], small["smem_optin"], small["sm_count"]))
    assert form.STAGES < 7 and cfg.WAVES == 1
    narrow = dict(sm_count=152, smem_per_sm=60 * 1024, smem_optin=59 * 1024)  # a 32-row CTA never shares an SM here: one stage, two waves, still served
    form = kcfg.pick(C_IN4, 32, **narrow)
    cfg = kcfg.resolve_form(C_IN4, 32, form, kcfg.part_readings(narrow["smem_per_sm"], narrow["smem_optin"], narrow["sm_count"]))
    assert form.STAGES == 1 and cfg.SMEM_RESIDENT == 1 and cfg.WAVES == 2
    with pytest.raises(NotImplementedError, match="opt-in"):
        kcfg.pick(C_IN4, 32, sm_count=152, smem_per_sm=16 * 1024, smem_optin=15 * 1024)


@pytest.mark.cpu_only_test
def test_pick_returns_a_form_and_a_form_holds_no_numerics():
    """The structural separation: the pick's return type has no field of the numerics, so no pick can change the split."""
    form_fields, numerics_fields = {f.name for f in fields(Form)}, {f.name for f in fields(Numerics)}
    assert not form_fields & numerics_fields and "SPLIT_K" not in form_fields and "GEOM" not in form_fields
    assert numerics_fields == {"GEOM", "SPLIT_K", "SCALE_FORM"} and "SCALE_FORM" not in form_fields
    assert isinstance(kcfg.pick(C_IN4, 1, **SM100_READING), Form)
    for numerics in CLASSES:
        k = build("cpu", numerics)
        assert {k.cfg_for(rows).SPLIT_K for rows in range(1, 33)} == {numerics.SPLIT_K}
        assert {k.cfg_for(rows).NUMERICS for rows in range(1, 33)} == {numerics}
        widest = weight_tiles(numerics)[-1]  # the 128-row tile wherever the class takes it
        given = build("cpu", numerics, **class_arm(numerics, dict(form=Form(MMA_M=widest, STAGES=2))))
        assert {given.cfg_for(rows).SPLIT_K for rows in range(1, 33)} == {numerics.SPLIT_K}
        assert {given.cfg_for(rows).NUMERICS for rows in range(1, 33)} == {numerics}, "a form holds no scale form either"


@pytest.mark.cpu_only_test
def test_smem_mirror_and_barrier_constants():
    """The shared-memory mirror in the kernel's allocation order, the barrier init counts (SUM(issuing lanes) == init) and the reduction's
    byte count."""
    assert kcfg.smem_bytes(64, 8, 4, 7) == 71040 and kcfg.smem_bytes(64, 8, 4, 11) == 107904 and kcfg.smem_bytes(64, 16, 4, 11) == 125312
    assert kcfg.smem_bytes(64, 8, 1, 16) == kcfg._align_up(64 * 128 * 16 + 8 * 128 * 16 + 2 * 16 * 8 + 2 * 8 + 4, 128)
    # the walk, spelled out for one form: weight ring | activation ring | 2 x STAGES + 2 barriers | base pointer | mailbox | its barrier
    size = 64 * 128 * 7 + 8 * 128 * 7  # 57,344 + 7,168
    size += 2 * 7 * 8 + 2 * 8  # the two stage arrays and the two single barriers
    size = kcfg._align_up(size + 4, 128)  # the tensor-memory base pointer, then the mailbox's alignment
    size += 3 * 64 * 8 * 4 + 8  # three peer tiles of fp32 and the reduction barrier
    assert kcfg._align_up(size, 128) == 71040
    assert (kcfg.FULL_BAR_ARRIVERS, kcfg.EMPTY_BAR_ARRIVERS, kcfg.MMA_DONE_BAR_ARRIVERS, kcfg.REDUCE_BAR_ARRIVERS) == (2, 1, 1, 1)
    assert kcfg.TMEM_BAR_ARRIVERS == 32 + 128 == kcfg.MMA_WARP_LANES + kcfg.EPILOGUE_THREADS
    assert kcfg.MMAS_PER_K_TILE == 4 and kcfg.K_TILE == 128 and kcfg.THREADS_PER_CTA == 256
    for numerics in CLASSES:
        for tile in kcfg.TOKEN_TILES:
            cfg = kcfg.Cfg(GEOM=numerics.GEOM, SPLIT_K=numerics.SPLIT_K, ROWS=tile, TOKEN_TILE=tile)
            assert cfg.VALUES_PER_THREAD == 64 * tile // 128 and cfg.VALUES_PER_THREAD % 4 == 0
            assert cfg.REDUCE_TX_BYTES == (numerics.SPLIT_K - 1) * 128 * cfg.VALUES_PER_THREAD * 4  # 16 B per remote store, every peer thread
            assert cfg.WEIGHT_STAGE_BYTES + cfg.ACTIVATION_STAGE_BYTES == (64 + tile) * 128  # the two expects of one full barrier
            assert cfg.K_TILES_PER_SLICE * numerics.SPLIT_K == numerics.GEOM.K_TILES


@pytest.mark.cpu_only_test
def test_tensor_memory_ledger_declines_a_parked_form_by_name():
    """What the launcher places (shared memory alone) times the columns a CTA allocates must fit an SM's 512: three CTAs of 71,040 B with
    256 columns each do not, and the validator says so; 64 and 128 columns fit beside three, 256 beside two."""
    part = kcfg.part_readings(SM100_READING["smem_per_sm"], SM100_READING["smem_optin"], SM100_READING["sm_count"])

    def cfg(rows, cols, stages=7):
        return kcfg.resolve_form(C_IN4, rows, Form(MMA_M=64, STAGES=stages, TMEM_COLS=cols), part)

    parked = cfg(1, 256)
    assert parked.SMEM_RESIDENT == 3 and parked.RUNNING == 2 and parked.SMEM_RESIDENT * parked.TMEM_COLS == 768
    with pytest.raises(ValueError, match="tensor-memory ledger"):
        kcfg.validate_cfg(parked)
    for cols in (32, 64, 128):
        kcfg.validate_cfg(cfg(1, cols))
    kcfg.validate_cfg(cfg(9, 256))  # token tile 16: 84,352 B, two per SM
    kcfg.validate_cfg(cfg(1, 256, stages=11))  # 107,904 B, two per SM
    with pytest.raises(ValueError, match="the form cannot be served"):
        entry.Fp8ProjectionDecode("cpu", G_IN, form=Form(TMEM_COLS=256))
    assert entry.Fp8ProjectionDecode("cpu", G_IN, form=Form(TMEM_COLS=128)).cfg_for(1).TMEM_COLS == 128
    # the other side of the ledger: a one-stage CTA is so small that shared memory alone would place 18 on an SM at split 2 -- more than
    # the 16 that hold 32 columns each; the count is the shared-memory bound (an upper bound of what the launcher places)
    tiny = kcfg.resolve_form(C_OUT2, 1, Form(MMA_M=64, STAGES=1), part)
    assert (tiny.SMEM_BYTES, tiny.SMEM_RESIDENT) == (11520, 18)
    with pytest.raises(ValueError, match=r"18 CTAs of 11520 B .*576 > 512"):
        kcfg.validate_cfg(tiny)
    kcfg.validate_cfg(kcfg.resolve_form(C_IN4, 1, Form(MMA_M=64, STAGES=1), part))  # 15,616 B: 14 per SM, 448 columns
    kcfg.validate_cfg(kcfg.resolve_form(C_OUT2, 1, Form(MMA_M=64, STAGES=2), part))


@pytest.mark.cpu_only_test
def test_given_forms_of_the_classes_run_as_written_meet_their_bounds_by_name():
    """The bounds a given ``form`` meets at the four classes run as written, on the reference readings.  The ring holds at most the K
    tiles of ONE slice -- 12 at ``(5120, 6144)`` split 4, 24 at split 2, 40 at the two split-1 classes -- and one stage more is a
    ``ValueError`` naming both counts.  The tensor-memory ledger at split 1, where no reduction mailbox pads a small CTA: a one-stage
    ring of the 64-row weight tile would sit 22 to an SM and is declined, the same ring of the 128-row tile (12 to an SM) and two
    stages are served.  256 tensor-memory columns fit where the table row places at most two CTAs on an SM (the split-1 classes and
    ``(5120, 6144)`` split 2) and are declined where it places three (``(5120, 6144)`` split 4 up to 8 rows).  And a given form is
    taken as given: it releases the tensor memory early unless it says ``HOLD_TMEM``, with which it is the pick's own rendering."""
    part = kcfg.part_readings(SM100_READING["smem_per_sm"], SM100_READING["smem_optin"], SM100_READING["sm_count"])
    for numerics, slice_tiles in zip(AS_WRITTEN, (12, 24, 40, 40)):
        assert numerics.GEOM.K_TILES // numerics.SPLIT_K == slice_tiles
        geometry, split = numerics.GEOM, numerics.SPLIT_K
        with pytest.raises(
            ValueError, match=rf"{slice_tiles + 1} stages exceed the {slice_tiles} K tiles of one slice of K {geometry.IN_FEATURES} at split_k {split}"
        ):
            entry.Fp8ProjectionDecode("cpu", geometry, split_k=split, form=Form(STAGES=slice_tiles + 1))
        mma_m, stages = kcfg.PICKS[numerics][0][2:]
        pick = entry.Fp8ProjectionDecode("cpu", geometry, split_k=split)
        given = entry.Fp8ProjectionDecode("cpu", geometry, split_k=split, form=Form(MMA_M=mma_m, STAGES=stages))
        held = entry.Fp8ProjectionDecode("cpu", geometry, split_k=split, form=Form(MMA_M=mma_m, STAGES=stages, HOLD_TMEM=True))
        for rows in range(1, kcfg.ONE_TILE_ROWS + 1):
            assert pick.cfg_for(rows).HOLD_TMEM and not given.cfg_for(rows).HOLD_TMEM, (cid(numerics), rows)
            assert held.key(rows) == pick.key(rows) != given.key(rows), (cid(numerics), rows)
    for numerics in (C_16K1, C_14K1):
        tiny = kcfg.resolve_form(numerics, 1, Form(MMA_M=64, STAGES=1), part)
        assert (tiny.SMEM_BYTES, tiny.SMEM_RESIDENT, tiny.MAILBOX_ELEMENTS) == (9344, 22, 0)
        with pytest.raises(ValueError, match=r"22 CTAs of 9344 B .*704 > 512"):
            kcfg.validate_cfg(tiny)
        with pytest.raises(ValueError, match="the form cannot be served at 1 rows"):
            entry.Fp8ProjectionDecode("cpu", numerics.GEOM, split_k=1, form=Form(MMA_M=64, STAGES=1))
        for form, resident in ((Form(MMA_M=128, STAGES=1), 12), (Form(MMA_M=64, STAGES=2), 11), (Form(MMA_M=128, STAGES=2), 6)):
            cfg = kcfg.resolve_form(numerics, 1, form, part)
            kcfg.validate_cfg(cfg)
            assert cfg.SMEM_RESIDENT == resident, (cid(numerics), form)
    for numerics, resident in ((C_5K2, (2, 1, 1)), (C_16K1, (1, 1, 1)), (C_14K1, (1, 1, 1))):
        mma_m, stages = kcfg.PICKS[numerics][0][2:]
        wide = entry.Fp8ProjectionDecode("cpu", numerics.GEOM, split_k=numerics.SPLIT_K, form=Form(MMA_M=mma_m, STAGES=stages, TMEM_COLS=256))
        assert tuple(wide.cfg_for(rows).SMEM_RESIDENT for rows in (1, 9, 17)) == resident and {c.TMEM_COLS for c in wide.cfgs.values()} == {256}
    with pytest.raises(ValueError, match=r"cannot be served at 1 rows .*3 CTAs of 71040 B .*768 > 512"):
        entry.Fp8ProjectionDecode("cpu", G_5K, form=Form(MMA_M=64, STAGES=7, TMEM_COLS=256))


def _cfg(**kw):
    base = kcfg.Cfg(GEOM=G_IN, SPLIT_K=4, ROWS=1)
    return replace(base, **kw)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "overrides, token",
    [
        (dict(MMA_M=32), "MMA_M"),
        (dict(GEOM=Geometry(4600, 8192), MMA_M=64), "MMA_M"),
        (dict(GEOM=Geometry(4608, 8200)), "multiple of 128"),
        (dict(SPLIT_K=3), "split_k"),
        (dict(ROWS=-1), "rows"),
        (dict(ROWS=33, TOKEN_TILE=32), "rows"),
        (dict(ROWS=kcfg.MAX_ROWS, TOKEN_TILE=32), "rows"),  # a row count above one tile is never a rendering's own: the token grid's is 0
        (dict(ROWS=kcfg.GRID_ROWS), "token-grid rendering runs the 32-row token tile"),
        (dict(ROWS=kcfg.GRID_ROWS, TOKEN_TILE=16, TMEM_COLS=32, HOLD_TMEM=True), "token-grid rendering runs the 32-row token tile"),
        (dict(ROWS=kcfg.GRID_ROWS, TOKEN_TILE=32), "token-grid rendering releases the tensor memory late"),
        (dict(ROWS=9, TOKEN_TILE=8), "token tile"),
        (dict(TOKEN_TILE=12), "token tile"),
        (dict(STAGES=0), "STAGES"),
        (dict(STAGES=17), "17 stages exceed the 16 K tiles"),
        (dict(TMEM_COLS=48), "TMEM_COLS"),
        (dict(TMEM_COLS=16), "TMEM_COLS"),
        (dict(PDL=1), "PDL"),
        (dict(HOLD_TMEM=None), "HOLD_TMEM"),
        (dict(STAGES=16, ROWS=17, TOKEN_TILE=32, SMEM_OPTIN_BYTES=100 * 1024), "opt-in"),
        (dict(SMEM_OPTIN_BYTES=0), "positive int"),
        (dict(SMEM_PER_SM_BYTES=1024, SMEM_OPTIN_BYTES=2048), "cannot exceed"),
        (dict(SCALE_FORM="per_row"), "scale_form must be one of"),
        (dict(SCALE_FORM=None), "scale_form must be one of"),
        (dict(SCALE_FORM=kcfg.SCALE_PER_CHANNEL_ROW), "HOLD_TMEM"),
        (dict(SCALE_FORM=kcfg.SCALE_PER_CHANNEL_ROW, HOLD_TMEM=True, MMA_M=128), "split_k 4 takes the 64-row weight tile only"),
    ],
)
def test_cfg_knobs_validate_by_name(overrides, token):
    with pytest.raises(ValueError, match=token):
        kcfg.validate_cfg(_cfg(**overrides))


@pytest.mark.cpu_only_test
def test_token_tile_and_the_row_ceiling():
    """One token tile up to 32 rows, the 32-row tile of a token grid above (whatever the floor), and the ceiling: 8,192 rows are
    accepted, 8,193 are the typed decline."""
    assert (kcfg.ONE_TILE_ROWS, kcfg.MAX_ROWS, kcfg.GRID_ROWS) == (32, 8192, 0)
    assert [kcfg.token_tile_for(r) for r in (1, 8, 9, 16, 17, 32)] == [8, 8, 16, 16, 32, 32]
    assert kcfg.token_tile_for(3, floor=16) == 16 and kcfg.token_tile_for(20, floor=16) == 32 and kcfg.tmem_cols_for(32) == 32
    assert [kcfg.token_tile_for(r) for r in (33, 64, 65, 8191, 8192)] == [32] * 5 and kcfg.token_tile_for(33, floor=8) == 32
    assert [kcfg.token_tiles_for(r) for r in (1, 32, 33, 64, 65, 8191, 8192)] == [1, 1, 2, 2, 3, 256, 256]
    assert kcfg.token_tiles_for(3, floor=16) == 1
    for bad in (0, -1, 1.0, True):
        with pytest.raises(ValueError, match="positive int"):
            kcfg.token_tile_for(bad)
        with pytest.raises(ValueError, match="positive int"):
            kcfg.token_tiles_for(bad)
    for past in (8193, 16384, 1 << 20):
        with pytest.raises(NotImplementedError, match="at most 8192 rows"):
            kcfg.token_tile_for(past)
        with pytest.raises(NotImplementedError, match="at most 8192 rows"):
            kcfg.token_tiles_for(past)
    with pytest.raises(ValueError, match="TOKEN_TILE"):
        kcfg.token_tile_for(1, floor=12)
    with pytest.raises(ValueError, match="TOKEN_TILE"):
        kcfg.token_tile_for(40, floor=12)


def _grid_arithmetic(cfg, rows):
    """The launch of a token grid restated from the rendering's fields: one thread block per weight tile along x; along y one per K
    slice of each of the ``ceil(rows / 32)`` token tiles; 256 threads; the reservation of the 32-row tile."""
    grid = (cfg.GEOM.OUT_FEATURES // cfg.MMA_M, -(-rows // 32) * cfg.SPLIT_K, 1)
    return (grid, (256, 1, 1), kcfg.smem_bytes(cfg.MMA_M, 32, cfg.SPLIT_K, cfg.STAGES))


GRID_ROW_COUNTS = (33, 63, 64, 65, 100, 1024, 4097, 8191, 8192)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("numerics", CLASSES, ids=cid)
def test_rows_above_one_tile_run_the_one_token_grid_rendering(numerics):
    """Host-only, every served class.  Every row count from 33 to 8,192 runs ONE rendering (``grid_cfg``): its row count is not a
    compile key (``ROWS`` is 0 and one key serves them all), it runs the 32-row token tile at the table row of 32 rows -- the weight
    tile, the ring depth and the tensor-memory columns of the class's 32-row rendering -- and releases the tensor memory late at
    EVERY class, the one-wave ones included.  Its launch is the 32-row launch once per token tile along y.  The 32 one-tile
    renderings are what they were."""
    k = build("cpu", numerics)
    one_tile = k.cfg_for(32)
    grid = k.grid_cfg
    assert all(k.cfg_for(rows) is grid for rows in GRID_ROW_COUNTS) and len({k.key(rows) for rows in GRID_ROW_COUNTS}) == 1
    assert sorted(k.cfgs) == list(range(1, 33)) and grid not in k.cfgs.values() and all(not c.TOKEN_GRID for c in k.cfgs.values())
    assert len({k.key(rows) for rows in (*range(1, 33), *GRID_ROW_COUNTS)}) == 33, "32 one-tile renderings and the token grid's"
    assert grid.TOKEN_GRID and grid.ROWS == kcfg.GRID_ROWS and grid.NUMERICS == numerics and grid.TOKEN_TILE == 32
    assert grid.HOLD_TMEM is True and one_tile.HOLD_TMEM is (numerics not in kcfg.ONE_WAVE_CLASSES)
    assert grid == replace(one_tile, ROWS=kcfg.GRID_ROWS, HOLD_TMEM=True), "the 32-row rendering with a run-time row count and the late release"
    kcfg.validate_cfg(grid)
    assert grid.SMEM_RESIDENT * grid.TMEM_COLS <= 512 and grid.SMEM_BYTES <= grid.SMEM_OPTIN_BYTES
    for rows in GRID_ROW_COUNTS:
        shape = k.launch_shape_for(rows)
        assert shape == _grid_arithmetic(grid, rows) and shape.grid == kcfg.grid_for(grid, rows), (rows, shape)
        tiles = -(-rows // 32)
        assert shape.grid[0] * shape.grid[1] == grid.CTAS * tiles and shape.grid[1] == numerics.SPLIT_K * tiles and shape.grid[1] % numerics.SPLIT_K == 0
        assert shape.shared_memory == k.launch_shape_for(32).shared_memory and shape.grid[1] <= 65535
        form = k.form_for(rows)
        assert form == asdict(grid) and form["ROWS"] == 0 and form["TOKEN_TILE"] == 32 and form["HOLD_TMEM"] is True
        assert k.kernel_symbols_for(rows) == ()
    assert k.launch_shape_for(32).grid == (grid.N // grid.MMA_M, numerics.SPLIT_K, 1) == kcfg.grid_for(one_tile, 32)
    text = grid.SYMBOL_TEXT
    if numerics in kcfg.SHAPE_SYMBOL_CLASSES:
        assert text == ""
    else:  # ``r0``: no one-tile rendering of the entry carries it
        assert f"s{numerics.SPLIT_K}r0_m{grid.MMA_M}g{grid.STAGES}t32c{grid.TMEM_COLS}_" in text and text.endswith("v1") == per_channel_row(numerics)
        assert text not in {c.SYMBOL_TEXT for c in k.cfgs.values()} and len(text) <= 43
    assert "a grid of 32-row token tiles" in grid.describe() and "rows 32" in one_tile.describe()


@pytest.mark.cpu_only_test
def test_the_token_grid_rendering_holds_the_tensor_memory_under_every_given_form():
    """Host-only.  A caller's ``form`` says how the ONE-TILE renderings run; the token-grid rendering takes its weight tile, ring
    depth, columns and weight stream as written and ALWAYS the 32-row token tile and the late tensor-memory release -- an early
    release or a narrower token-tile floor of the form reach the one-tile renderings only.  A form the 32-row tile cannot hold on
    the part is declined at construction (its 32-row rendering declines too)."""
    for numerics in (C_IN4, C_OUT2, C_5K4, C_16K1):
        for form in (Form(MMA_M=64, STAGES=4), Form(MMA_M=64, STAGES=4, TOKEN_TILE=8), Form(MMA_M=64, STAGES=2, TOKEN_TILE=16, PREWAIT_WEIGHTS=False)):
            k = build("cpu", numerics, form=form)
            assert not k.cfg_for(32).HOLD_TMEM and k.cfg_for(1).TOKEN_TILE == (form.TOKEN_TILE or 8), cid(numerics)
            for rows in (33, 8192):
                cfg = k.cfg_for(rows)
                assert cfg.HOLD_TMEM is True and cfg.TOKEN_TILE == 32 and cfg.TOKEN_GRID, (cid(numerics), form, rows)
                assert (cfg.MMA_M, cfg.STAGES, cfg.TMEM_COLS, cfg.PREWAIT_WEIGHTS) == (form.MMA_M, form.STAGES, 32, form.PREWAIT_WEIGHTS)
        held = build("cpu", numerics, form=Form(MMA_M=64, STAGES=4, HOLD_TMEM=True))
        assert held.grid_cfg == build("cpu", numerics, form=Form(MMA_M=64, STAGES=4)).grid_cfg, "the release order of the form does not reach the token grid"
        assert build("cpu", numerics, pdl=True).grid_cfg.PDL and build("cpu", numerics, pdl=True, pdl_release=False).grid_cfg.PDL_RELEASE is False
    # the pick of a one-wave class is lowered to one wave for one tile only: the token grid runs the table row of 32 rows as written
    for numerics in kcfg.ONE_WAVE_CLASSES:
        for sm_count in (64, 148, 152, 212):
            band = next((m, g) for lo, hi, m, g in kcfg.PICKS[numerics] if lo <= 32 <= hi)
            form = kcfg.pick(numerics, 8192, sm_count, SM100_READING["smem_per_sm"], SM100_READING["smem_optin"])
            assert (form.MMA_M, form.STAGES, form.HOLD_TMEM) == (*band, True) and form == kcfg.pick(numerics, 33, sm_count, 233472, 232448)
    for past in (8193, 1 << 20):
        with pytest.raises(NotImplementedError, match="at most 8192 rows"):
            kcfg.pick(C_IN4, past, **SM100_READING)
        with pytest.raises(NotImplementedError, match="at most 8192 rows"):
            kcfg.resolve_form(C_IN4, past, Form(), kcfg.part_readings(233472, 232448, 152))


# values of ``Form.HOLD_TMEM`` that are not a ``bool``: two strings (a non-empty one is truthy, ``"False"`` too), None, three numbers
MALFORMED_HOLD_TMEM = ("False", "", None, 0, 1, 1.0)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("value", MALFORMED_HOLD_TMEM, ids=repr)
def test_a_tensor_memory_release_that_is_not_a_bool_is_declined_at_construction(value):
    """Host-only, through the constructor.  ``Form.HOLD_TMEM`` reaches the validator as given, never converted: a value that is not a
    ``bool`` is a ``ValueError`` at construction that names the field and the value, at a one-wave class, at a class run as written
    and in the per-channel-row form -- so no entry exists whose renderings hold a truth value read out of it.  Regression: the
    resolution once converted the field, and ``Form(HOLD_TMEM="False")`` built an entry that released LATE at every row count."""
    for numerics in (C_IN4, C_5K4, C_34K4R):
        with pytest.raises(ValueError, match="HOLD_TMEM must be a bool, got ") as declined:
            build("cpu", numerics, form=Form(MMA_M=64, STAGES=4, HOLD_TMEM=value))
        text = str(declined.value)
        assert "the form cannot be served at 1 rows" in text and text.endswith(f"got {value!r}"), text


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("value", MALFORMED_HOLD_TMEM, ids=repr)
def test_a_tensor_memory_release_that_is_not_a_bool_is_declined_at_one_token_tile_and_in_the_token_grid(value):
    """Host-only, the resolution of one row count and its validation (what the constructor runs per rendering).  At one token tile
    (1 and 32 rows) AND in the token grid (33 and 8,192 rows) the rendering holds the given value itself, and the validator declines
    it by the field's name: the grid's own late release replaces a ``bool`` only, so it never hides a malformed field."""
    reading = kcfg.part_readings(SM100_READING["smem_per_sm"], SM100_READING["smem_optin"], SM100_READING["sm_count"])
    for rows in (1, 32, 33, 8192):
        cfg = kcfg.resolve_form(C_IN4, rows, Form(MMA_M=64, STAGES=4, HOLD_TMEM=value), reading)
        assert cfg.HOLD_TMEM is value and cfg.TOKEN_GRID == (rows > 32), (rows, cfg)
        with pytest.raises(ValueError, match="HOLD_TMEM must be a bool, got ") as declined:
            kcfg.validate_cfg(cfg)
        assert str(declined.value).endswith(f"got {value!r}"), (rows, str(declined.value))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("value", [True, False])
def test_a_bool_tensor_memory_release_is_taken_as_given_at_one_token_tile_and_late_in_the_token_grid(value):
    """Host-only, through the constructor.  A ``bool`` is accepted: every one-tile rendering holds the form's own value (the object
    itself, 1 .. 32 rows) and the token-grid rendering holds True whichever it is -- the grid's own late release, the one thing it
    does with the field.  The two forms therefore differ in their one-tile renderings and share the token grid's."""
    for numerics in (C_IN4, C_OUT2, C_5K4, C_16K1):
        k = build("cpu", numerics, form=Form(MMA_M=64, STAGES=4, HOLD_TMEM=value))
        assert all(k.cfg_for(rows).HOLD_TMEM is value for rows in range(1, 33)), cid(numerics)
        assert all(k.cfg_for(rows).HOLD_TMEM is True and k.cfg_for(rows).TOKEN_GRID for rows in (33, 64, 8192)), cid(numerics)
        assert k.form_for(1)["HOLD_TMEM"] is value and k.form_for(33)["HOLD_TMEM"] is True
        other = build("cpu", numerics, form=Form(MMA_M=64, STAGES=4, HOLD_TMEM=not value))
        assert k.grid_cfg == other.grid_cfg and k.cfg_for(32) != other.cfg_for(32), cid(numerics)
    # the per-channel-row form ships the late release only: its one-tile renderings decline False by name, and True builds
    with pytest.raises(ValueError, match="HOLD_TMEM=True, got HOLD_TMEM=False"):
        build("cpu", C_34K4R, form=Form(MMA_M=64, STAGES=4, HOLD_TMEM=False))
    held = build("cpu", C_34K4R, form=Form(MMA_M=64, STAGES=4, HOLD_TMEM=True))
    assert all(held.cfg_for(rows).HOLD_TMEM is True for rows in (1, 32, 33, 8192))


@pytest.mark.cpu_only_test
def test_served_classes_decline_every_other_pair_by_name():
    assert kcfg.check_numerics(G_IN) == C_IN4 and kcfg.check_numerics(G_IN, 2) == C_IN2 and kcfg.check_numerics(G_OUT) == C_OUT2
    for geometry, split in ((G_IN, 1), (G_OUT, 1), (G_OUT, 4)):  # legal cuts of the K tiles, never validated
        with pytest.raises(NotImplementedError, match="validated"):
            kcfg.check_numerics(geometry, split)
    with pytest.raises(ValueError, match="split_k must be one of"):
        kcfg.check_numerics(G_IN, 3)
    with pytest.raises(NotImplementedError, match="out features 5120, in features 4096"):
        kcfg.check_numerics(Geometry(5120, 4096))
    with pytest.raises(TypeError, match="Geometry"):
        kcfg.check_numerics((4608, 8192))


@pytest.mark.cpu_only_test
def test_classes_run_as_written_are_served_at_their_splits_and_declined_at_every_other():
    """``(5120, 6144)`` at split 4 (the geometry's default) and at split 2; ``(16384, 5120)`` and ``(14336, 5120)`` at split 1 only,
    which is NOT their default: such an entry is built with an explicit ``split_k``, and the decline of the default says so.  Every
    decline of a served geometry names the splits that geometry is served at."""
    assert kcfg.check_numerics(G_5K) == C_5K4 and kcfg.check_numerics(G_5K, 2) == C_5K2
    assert kcfg.check_numerics(G_16K, 1) == C_16K1 and kcfg.check_numerics(G_14K, 1) == C_14K1
    assert [c.SPLIT_K for c in AS_WRITTEN] == [4, 2, 1, 1] and len(set(kcfg.SERVED_CLASSES)) == len(kcfg.SERVED_CLASSES) == 12
    for geometry in (G_16K, G_14K):
        with pytest.raises(
            NotImplementedError, match=rf"serves split_k 1 at {geometry.describe()} \(validated\); got split_k 4 -- the default of the geometry; pass split_k"
        ):
            kcfg.check_numerics(geometry)
        with pytest.raises(NotImplementedError, match=r"got split_k 4 -- the default of the geometry; pass split_k"):
            entry.Fp8ProjectionDecode("cpu", geometry)
        for split in (2, 4):
            with pytest.raises(NotImplementedError, match=rf"serves split_k 1 at {geometry.describe()} \(validated\); got split_k {split}$"):
                kcfg.check_numerics(geometry, split)
    with pytest.raises(NotImplementedError, match=r"serves split_k 4 or 2 at out features 5120, in features 6144 \(validated\); got split_k 1$"):
        kcfg.check_numerics(G_5K, 1)
    with pytest.raises(NotImplementedError, match=r"serves split_k 4 or 2 at out features 4608, in features 8192 \(validated\); got split_k 1$"):
        kcfg.check_numerics(G_IN, 1)
    with pytest.raises(NotImplementedError, match=r"serves split_k 2 at out features 8192, in features 2048 \(validated\); got split_k 4$"):
        entry.Fp8ProjectionDecode("cpu", G_OUT, split_k=4)
    # an explicit split 1: one K slice per weight tile -- no reduction mailbox, a cluster of one, one row of thread blocks
    k = entry.Fp8ProjectionDecode("cpu", G_16K, split_k=1)
    cfg = k.cfg_for(6)
    assert (k.split_k, cfg.MAILBOX_ELEMENTS, cfg.REDUCE_TX_BYTES, cfg.K_TILES_PER_SLICE, cfg.CTAS) == (1, 0, 0, 40, 128)
    assert k.launch_shape_for(6) == ((128, 1, 1), (256, 1, 1), 139520)
    assert cfg.SMEM_BYTES == kcfg._align_up(128 * 128 * 8 + 8 * 128 * 8 + 2 * 8 * 8 + 2 * 8 + 4, 128)  # the rings, the barriers, the base pointer


@pytest.mark.cpu_only_test
def test_a_split_that_does_not_cut_the_k_tiles_evenly_is_declined_by_value(monkeypatch):
    """Every served geometry has a K tile count that 1 / 2 / 4 all divide, so the uneven-cut decline is shown on a modelled geometry of
    three K tiles admitted for this test only."""
    odd = Geometry(64, 3 * kcfg.K_TILE)
    monkeypatch.setattr(kcfg, "SERVED_GEOMETRIES", kcfg.SERVED_GEOMETRIES + (odd,))
    with pytest.raises(ValueError, match="split_k 2 does not cut the 3 K tiles"):
        kcfg.check_numerics(odd, 2)
    with pytest.raises(NotImplementedError, match="validated"):
        kcfg.check_numerics(odd)  # split 1 by the geometry rule: a legal cut, not a served class


@pytest.mark.cpu_only_test
def test_validator_declines_a_geometry_of_another_type_and_the_pick_an_unmeasured_class():
    with pytest.raises(TypeError, match="Cfg.GEOM must be a Geometry"):
        kcfg.validate_cfg(_cfg(GEOM=(4608, 8192)))
    with pytest.raises(ValueError, match="STAGES must be a positive int"):
        kcfg.validate_cfg(_cfg(STAGES=7.0))
    with pytest.raises(NotImplementedError, match="no measured form for out features 4608, in features 8192, split_k 1"):
        kcfg.pick(Numerics(G_IN, 1), 1, **SM100_READING)
    for bad in (dict(sm_count=0), dict(smem_per_sm=-1), dict(smem_optin=True)):
        with pytest.raises(ValueError, match="positive int"):
            kcfg.pick(C_IN4, 1, **dict(SM100_READING, **bad))


@pytest.mark.cpu_only_test
def test_per_channel_row_classes_are_served_in_their_form_at_their_explicit_split():
    """The five classes of the per-channel-row scale form, each served in THAT form at ONE split.  The default split (a function of
    the geometry alone) is 4 at all five geometries and a served class at ``(34816, 5120)`` only: the other four are built with an
    explicit ``split_k``, and the decline of the default says so.  A declined split names the splits the geometry is served at IN
    THAT FORM (``(5120, 6144)``: 4 and 2 per-tensor, 2 alone per-channel-row); a geometry in a form that does not serve it names the
    forms that do; a word outside the vocabulary is a ``ValueError`` that names the vocabulary."""
    assert CLASSES[:7] == PER_TENSOR_CLASSES and CLASSES[7:] == CHANNEL_ROW_CLASSES == [C_10K2R, C_14K1R, C_5K2R, C_34K4R, C_17K2R]
    assert [(c.GEOM, c.SPLIT_K) for c in CHANNEL_ROW_CLASSES] == [(G_10K, 2), (G_14K, 1), (G_5K, 2), (G_34K, 4), (G_17K, 2)]
    assert kcfg.SCALE_FORMS == ("per_tensor", "per_channel_row") and PER_CHANNEL_ROW == "per_channel_row"
    assert C_5K2.describe() == "out features 5120, in features 6144, split_k 2", "a per-tensor class is described as before"
    assert C_5K2R.describe() == "out features 5120, in features 6144, split_k 2, scale_form 'per_channel_row'"
    for numerics in CHANNEL_ROW_CLASSES:
        assert kcfg.check_numerics(numerics.GEOM, numerics.SPLIT_K, PER_CHANNEL_ROW) == numerics and kcfg.split_k_for(numerics.GEOM) == 4
        k = build("cpu", numerics)
        assert (k.numerics, k.scale_form, k.split_k, k.geometry) == (numerics, PER_CHANNEL_ROW, numerics.SPLIT_K, numerics.GEOM)
        assert sorted(k.cfgs) == list(range(1, 33)) and {c.NUMERICS for c in k.cfgs.values()} == {numerics}
        assert all(c.SCALE_FORM == PER_CHANNEL_ROW and c.HOLD_TMEM for c in k.cfgs.values())
    # the default split: the class itself at (34816, 5120), a decline that names the served split everywhere else
    assert kcfg.check_numerics(G_34K, scale_form=PER_CHANNEL_ROW) == C_34K4R
    assert entry.Fp8ProjectionDecode("cpu", G_34K, scale_form=PER_CHANNEL_ROW).numerics == C_34K4R
    for numerics in (C_10K2R, C_14K1R, C_5K2R, C_17K2R):
        at = f"{numerics.GEOM.describe()} under scale_form 'per_channel_row'"
        with pytest.raises(NotImplementedError, match=rf"serves split_k {numerics.SPLIT_K} at {at}.* got split_k 4 .*the default.* pass split_k"):
            kcfg.check_numerics(numerics.GEOM, scale_form=PER_CHANNEL_ROW)
        with pytest.raises(NotImplementedError, match=r"got split_k 4 -- the default of the geometry; pass split_k"):
            entry.Fp8ProjectionDecode("cpu", numerics.GEOM, scale_form=PER_CHANNEL_ROW)
    with pytest.raises(NotImplementedError, match=rf"serves split_k 4 at {G_34K.describe()} under scale_form 'per_channel_row'.* got split_k 2"):
        kcfg.check_numerics(G_34K, 2, PER_CHANNEL_ROW)
    with pytest.raises(NotImplementedError, match=rf"serves split_k 2 at {G_5K.describe()} under scale_form 'per_channel_row'.* got split_k 4"):
        kcfg.check_numerics(G_5K, 4, PER_CHANNEL_ROW)  # split 4 is a per-tensor class of this geometry, not one of this form
    # a served geometry in a scale form that does not serve it: the decline names the forms that do
    for geometry, split in ((G_IN, None), (G_OUT, None), (G_16K, 1)):
        with pytest.raises(NotImplementedError, match=rf"serves {geometry.describe()} under scale_form 'per_tensor'.* got scale_form 'per_channel_row'"):
            kcfg.check_numerics(geometry, split, PER_CHANNEL_ROW)
    for geometry, split in ((G_10K, 2), (G_34K, None), (G_17K, 2)):
        with pytest.raises(NotImplementedError, match=rf"serves {geometry.describe()} under scale_form 'per_channel_row'.* got scale_form 'per_tensor'"):
            kcfg.check_numerics(geometry, split)
        with pytest.raises(NotImplementedError, match=r"under scale_form 'per_channel_row'.* got scale_form 'per_tensor'"):
            entry.Fp8ProjectionDecode("cpu", geometry, split_k=split)
    # a geometry no form serves: the decline names the geometries of the form that was asked for, and no other
    unserved = Geometry(5120, 4096)
    for scale_form, served in ((None, PER_TENSOR_CLASSES), (PER_CHANNEL_ROW, CHANNEL_ROW_CLASSES)):
        with pytest.raises(NotImplementedError, match=rf"got {unserved.describe()}") as declined:
            kcfg.check_numerics(unserved, scale_form=scale_form)
        named = [g for g in kcfg.SERVED_GEOMETRIES if g.describe() in str(declined.value)]
        assert named == [g for g in kcfg.SERVED_GEOMETRIES if g in {c.GEOM for c in served}] and len(named) == 5, (scale_form, str(declined.value))
        assert ("scale_form 'per_channel_row'" in str(declined.value)) == (scale_form == PER_CHANNEL_ROW), str(declined.value)
    # the two geometries served in both forms: each form has its own classes
    assert kcfg.check_numerics(G_5K, 2) == C_5K2 != C_5K2R and kcfg.check_numerics(G_14K, 1) == C_14K1 != C_14K1R
    assert kcfg.served_scale_forms(G_5K) == kcfg.served_scale_forms(G_14K) == kcfg.SCALE_FORMS
    assert kcfg.served_scale_forms(G_IN) == ("per_tensor",) and kcfg.served_scale_forms(G_34K) == ("per_channel_row",)
    # the vocabulary: None is the per-tensor form; any other word is declined by value, in front of every other check
    assert kcfg.check_numerics(G_IN, scale_form=None) == kcfg.check_numerics(G_IN, scale_form="per_tensor") == C_IN4
    assert entry.Fp8ProjectionDecode("cpu", G_IN).scale_form == entry.Fp8ProjectionDecode("cpu", G_IN, scale_form="per_tensor").scale_form == "per_tensor"
    for bad in ("per_row", "PER_TENSOR", "", 1, ("per_tensor",)):
        with pytest.raises(ValueError, match=r"scale_form must be one of \('per_tensor', 'per_channel_row'\) \(None = 'per_tensor'\), got"):
            kcfg.check_numerics(G_IN, scale_form=bad)
        with pytest.raises(ValueError, match="scale_form must be one of"):
            entry.Fp8ProjectionDecode("cpu", G_IN, scale_form=bad)
        with pytest.raises(ValueError, match="scale_form must be one of"):
            kcfg.check_geometry_form(G_IN, bad)


@pytest.mark.cpu_only_test
def test_per_channel_row_declines_an_early_tensor_memory_release_by_name():
    """The per-channel-row form ships the late tensor-memory release only.  A caller's own ``form`` that releases early -- ``HOLD_TMEM``
    left at its default, or spelled ``False`` -- is a ``ValueError`` at construction that names ``HOLD_TMEM`` and the scale form, at
    every class of the form; the same ``Form`` in the per-tensor form still constructs and is taken as given.  With ``HOLD_TMEM=True``
    the form of the pick's own tile and depth is the pick's rendering, and the ring bound of a given form holds as in every class."""
    for form in (Form(MMA_M=64, STAGES=7), Form(MMA_M=64, STAGES=7, HOLD_TMEM=False)):
        for numerics in CHANNEL_ROW_CLASSES:
            with pytest.raises(ValueError, match="HOLD_TMEM") as declined:
                build("cpu", numerics, form=form)
            text = str(declined.value)
            assert "scale_form='per_channel_row'" in text and "the form cannot be served at 1 rows" in text and "HOLD_TMEM=True" in text, text
        for numerics in (C_5K2, C_14K1):  # the per-tensor classes of the same geometry and split
            assert not any(c.HOLD_TMEM for c in build("cpu", numerics, form=form).cfgs.values()), "a per-tensor entry takes the form as given"
    pick = build("cpu", C_34K4R)
    with pytest.raises(ValueError, match=r"scale_form='per_channel_row' releases the tensor memory late .*HOLD_TMEM=True, got HOLD_TMEM=False"):
        kcfg.validate_cfg(replace(pick.cfg_for(1), HOLD_TMEM=False))
    kcfg.validate_cfg(replace(pick.cfg_for(1), HOLD_TMEM=False, SCALE_FORM=kcfg.SCALE_PER_TENSOR))  # the same rendering, per-tensor: served
    held = build("cpu", C_34K4R, form=Form(MMA_M=64, STAGES=7, HOLD_TMEM=True))
    assert all(held.key(rows) == pick.key(rows) for rows in range(1, kcfg.ONE_TILE_ROWS + 1)), "the late form of the pick's tile and depth is the pick"
    assert C_34K4R.GEOM.K_TILES // C_34K4R.SPLIT_K == 10
    with pytest.raises(ValueError, match=r"11 stages exceed the 10 K tiles of one slice of K 5120 at split_k 4"):
        build("cpu", C_34K4R, form=Form(MMA_M=64, STAGES=11, HOLD_TMEM=True))
    build("cpu", C_34K4R, form=Form(MMA_M=64, STAGES=10, HOLD_TMEM=True))


@pytest.mark.cpu_only_test
def test_per_channel_row_declines_the_128_row_weight_tile_at_a_split_above_one_by_name():
    """In the per-channel-row form a class with more than one K slice takes the 64-row weight tile only.  A caller's own ``form`` of the
    128-row tile is a ``ValueError`` at construction that names ``MMA_M``, the scale form and the split, at each of the four such
    classes and at every row count, while the 64-row tile at the same depth is served.  The split-1 class of the form takes both
    tiles, and the same ``Form`` at a per-tensor class of the same geometry and split still constructs and is taken as given."""
    part = kcfg.part_readings(SM100_READING["smem_per_sm"], SM100_READING["smem_optin"], SM100_READING["sm_count"])
    wide = Form(MMA_M=128, STAGES=4, HOLD_TMEM=True)
    sliced = [c for c in CHANNEL_ROW_CLASSES if c.SPLIT_K > 1]
    assert sliced == [C_10K2R, C_5K2R, C_34K4R, C_17K2R] and [weight_tiles(c) for c in CHANNEL_ROW_CLASSES] == [(64,), (64, 128), (64,), (64,), (64,)]
    assert all(weight_tiles(c) == (64, 128) for c in PER_TENSOR_CLASSES)
    for numerics in sliced:
        with pytest.raises(ValueError, match="MMA_M=64") as declined:
            build("cpu", numerics, form=wide)
        text = str(declined.value)
        assert "scale_form='per_channel_row'" in text and f"split_k {numerics.SPLIT_K}" in text and "the form cannot be served at 1 rows" in text, text
        for rows in range(1, kcfg.ONE_TILE_ROWS + 1):
            with pytest.raises(ValueError, match="64-row weight tile only"):
                kcfg.validate_cfg(kcfg.resolve_form(numerics, rows, wide, part))
            kcfg.validate_cfg(kcfg.resolve_form(numerics, rows, replace(wide, MMA_M=64), part))
    for mma_m in (64, 128):  # the split-1 class: no slice ships its sums, both tiles are served
        both = build("cpu", C_14K1R, form=Form(MMA_M=mma_m, STAGES=8, HOLD_TMEM=True))
        assert {c.MMA_M for c in both.cfgs.values()} == {mma_m}
    for form in (wide, replace(wide, HOLD_TMEM=False)):  # the per-tensor class of a geometry and split that declines the tile above
        assert {c.MMA_M for c in build("cpu", C_5K2, form=form).cfgs.values()} == {128}, "a per-tensor entry takes the form as given"
    cfg = kcfg.resolve_form(C_34K4R, 9, wide, part)
    with pytest.raises(ValueError, match=r"scale_form='per_channel_row' at split_k 4 takes the 64-row weight tile only .*MMA_M=64, got MMA_M=128"):
        kcfg.validate_cfg(cfg)
    kcfg.validate_cfg(replace(cfg, SCALE_FORM=kcfg.SCALE_PER_TENSOR))  # the same rendering, per-tensor: served


@pytest.mark.cpu_only_test
def test_kernel_object_declines_what_the_validator_declines():
    """The kernel object refuses, before anything is traced, a rendering the config's validator declines -- so no caller of the
    kernel module's own compile renders a form the host entry does not serve: the early tensor-memory release and the 128-row weight
    tile at a split above one in the per-channel-row form, and a knob outside its vocabulary.  A rendering the validator takes
    constructs."""
    msg = entry.dsl_error()
    if msg is not None:
        pytest.skip(msg)
    from cudnn.gemm.frost.projection_decode.kernel import fp8_projection_decode_e4m3 as kernel

    pick = build("cpu", C_34K4R).cfg_for(9)
    assert kernel.Fp8ProjectionDecodeKernel(pick).cfg == pick
    grid = build("cpu", C_OUT2).grid_cfg  # the token-grid rendering of a class whose one-tile renderings release early
    assert kernel.Fp8ProjectionDecodeKernel(grid).cfg == grid and grid.HOLD_TMEM
    for overrides, token in ((dict(HOLD_TMEM=False), "token-grid rendering releases the tensor memory late"), (dict(TOKEN_TILE=16), "32-row token tile")):
        declined = replace(grid, **overrides)
        with pytest.raises(ValueError, match=token):
            kcfg.validate_cfg(declined)
        with pytest.raises(ValueError, match=token):
            kernel.Fp8ProjectionDecodeKernel(declined)
        with pytest.raises(ValueError, match=token):
            kernel.compile_kernel(declined)
    for overrides, token in ((dict(HOLD_TMEM=False), "HOLD_TMEM=True"), (dict(MMA_M=128), "64-row weight tile only"), (dict(TMEM_COLS=48), "TMEM_COLS")):
        declined = replace(pick, **overrides)
        with pytest.raises(ValueError, match=token):
            kcfg.validate_cfg(declined)
        with pytest.raises(ValueError, match=token):
            kernel.Fp8ProjectionDecodeKernel(declined)
        with pytest.raises(ValueError, match=token):
            kernel.compile_kernel(declined)


@pytest.mark.cpu_only_test
def test_association_search_finds_scales_whose_two_associations_differ_in_bf16():
    """The helper of the association cell, on the host: for a row of exact sums it finds, per column, a weight scale whose
    ``s * (ws * xs)`` and ``(s * ws) * xs`` round to different bf16 values -- on a clear majority of the columns of a bounded seeded
    search -- and it reports exactly the columns where they differ."""
    gen = torch.Generator(device="cpu").manual_seed(5)
    sums = torch.randint(100, 4000, (64,), generator=gen).double() * (1 - 2 * torch.randint(0, 2, (64,), generator=gen))
    row_scale = torch.tensor(0.0036163330078125, dtype=torch.float32)
    weight_scale, found = association_scales(sums, row_scale)
    assert weight_scale.dtype == torch.float32 and weight_scale.shape == (64,) and int(found.sum()) >= 16, int(found.sum())
    kernel_order = (sums.float() * (weight_scale * row_scale)).to(torch.bfloat16)
    other_order = ((sums.float() * weight_scale) * row_scale).to(torch.bfloat16)
    assert torch.equal(raw(kernel_order) != raw(other_order), found)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("numerics", EDGE_SCALE_CLASSES, ids=cid)
def test_edge_scale_operands_hold_every_case_the_cell_names(numerics):
    """The operand set of the edge-scale cell, on the host: the builder asserts on the host's result every case the cell names, and
    here it runs on the operands the device cell launches (the same builder, the same exact-integer set) without a device -- a
    set-up the host's result does not hold fails on every host, not only where the kernel can be launched."""
    ops, want = edge_scale_operands(integer_operands(numerics, 32))
    assert want.shape == (9, numerics.GEOM.OUT_FEATURES) and want.dtype == torch.bfloat16
    assert ops["activation_scale"].shape == (9,) and ops["weight_scale"].shape == (numerics.GEOM.OUT_FEATURES,)


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the entry's typed declines (CPU tensors)
# ---------------------------------------------------------------------------------------------------------------------------
def _host_ops(geometry=G_OUT, rows=3):
    ops = make_operands(geometry, rows)
    ops["out"] = torch.zeros(rows, geometry.OUT_FEATURES, dtype=torch.bfloat16)
    return ops


def call_check(ops, device_cc=(10, 3), **kw):
    return entry.check_support(ops["weight"], ops["activation"], ops["scale"], ops["out"], device_cc=device_cc, **kw)


@pytest.mark.cpu_only_test
def test_served_operands_pass_the_host_checks_at_both_geometries():
    assert call_check(_host_ops(G_OUT, 3)) == 3 and call_check(_host_ops(G_OUT, 32)) == 32
    assert call_check(_host_ops(G_OUT, 33)) == 33, "one row past a token tile: a token grid"
    assert call_check(_host_ops(G_IN, 1), geometry=G_IN) == 1
    zero_dim = _host_ops()
    zero_dim["scale"] = zero_dim["scale"].reshape(())
    assert call_check(zero_dim) == 3
    wide = dict(
        weight=from_codes(torch.zeros(14336, 5120, dtype=torch.uint8)),
        activation=from_codes(torch.zeros(6, 5120, dtype=torch.uint8)),
        scale=torch.ones(1),
        out=torch.zeros(6, 14336, dtype=torch.bfloat16),
    )
    assert call_check(wide) == 6 and call_check(wide, geometry=G_14K) == 6
    with pytest.raises(ValueError, match=r"weight must be \[16384, 5120\]"):
        call_check(wide, geometry=G_16K)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "mutation, exc, token",
    [
        (lambda o: o.update(weight=o["weight"].view(torch.uint8)), TypeError, "weight must be"),
        (lambda o: o.update(activation=o["activation"].view(torch.uint8)), TypeError, "activation must be"),
        (lambda o: o.update(out=o["out"].float()), TypeError, "out must be"),
        (lambda o: o.update(scale=o["scale"].double()), TypeError, "scale must be"),
        (lambda o: o.update(scale=1.0), TypeError, "scale must be a torch.Tensor"),
        (lambda o: o.update(weight=None), TypeError, "weight must be a torch.Tensor"),
        (lambda o: o.update(activation=o["activation"][:, :-128]), ValueError, "activation must be"),
        (lambda o: o.update(activation=o["activation"][0]), ValueError, "activation must be"),
        (lambda o: o.update(activation=o["activation"][:0], out=o["out"][:0]), ValueError, "rows must be"),
        (lambda o: o.update(out=o["out"][:2]), ValueError, "out must be exactly"),
        (lambda o: o.update(out=torch.zeros(4, 8192, dtype=torch.bfloat16)), ValueError, "out must be exactly"),
        (lambda o: o.update(out=torch.zeros(3, 4096, dtype=torch.bfloat16)), ValueError, "out must be exactly"),
        (lambda o: o.update(scale=torch.ones(2)), ValueError, "one fp32 element"),
        (lambda o: o.update(out=torch.zeros(8192, 3, dtype=torch.bfloat16).t()), NotImplementedError, "contiguous"),
        (lambda o: o.update(weight=from_codes(torch.zeros(8192 * 2048 + 1, dtype=torch.uint8))[1:].view(8192, 2048)), ValueError, "32-byte aligned"),
        (lambda o: o.update(out=torch.zeros(3 * 8192 + 1, dtype=torch.bfloat16)[1:].view(3, 8192)), ValueError, "32-byte aligned"),
    ],
)
def test_typed_declines_name_the_operand(mutation, exc, token):
    ops = _host_ops()
    mutation(ops)
    with pytest.raises(exc, match=token):
        call_check(ops)


@pytest.mark.cpu_only_test
def test_declines_a_non_contiguous_weight_and_activation_without_a_copy():
    ops = _host_ops()
    wide = from_codes(torch.zeros(3, 2 * 2048, dtype=torch.uint8))
    ops["activation"] = wide[:, ::2]
    with pytest.raises(NotImplementedError, match="contiguous operands; activation"):
        call_check(ops)
    ops = _host_ops()
    ops["weight"] = from_codes(torch.zeros(2048, 8192, dtype=torch.uint8)).t()
    with pytest.raises(NotImplementedError, match="contiguous operands; weight"):
        call_check(ops)


def _empty_host_ops(numerics, rows):
    """Operands of ``rows`` rows whose bytes are never read (the binding checks read metadata only): uninitialised host storage."""
    g = numerics.GEOM
    ops = dict(
        weight=torch.empty(g.OUT_FEATURES, g.IN_FEATURES, dtype=torch.uint8).view(E4M3),
        activation=torch.empty(rows, g.IN_FEATURES, dtype=torch.uint8).view(E4M3),
        out=torch.empty(rows, g.OUT_FEATURES, dtype=torch.bfloat16),
    )
    if per_channel_row(numerics):
        return dict(ops, scale=(torch.empty(g.OUT_FEATURES, dtype=torch.float32), torch.empty(rows, dtype=torch.float32)))
    return dict(ops, scale=torch.empty(1, dtype=torch.float32))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("numerics", (C_OUT2, C_5K4, C_16K1, C_5K2R), ids=cid)
def test_the_row_ceiling_accepts_8192_rows_and_declines_8193_by_name(numerics):
    """The binding checks at the ceiling, both scale forms: 8,191 and 8,192 rows pass (one sequence's rows in ONE call), 8,193 are
    the typed decline -- at the check, at the entry's facts and at the plan-time compile; never another kernel."""
    kw = dict(geometry=numerics.GEOM, scale_form=numerics.SCALE_FORM)
    for rows in (8191, 8192):
        assert call_check(_empty_host_ops(numerics, rows), **kw) == rows
    with pytest.raises(NotImplementedError, match="at most 8192 rows per call; got 8193"):
        call_check(_empty_host_ops(numerics, 8193), **kw)
    k = build("cpu", numerics)
    for fact in (k.cfg_for, k.key, k.kernel_symbols_for, k.form_for, k.launch_shape_for, k.compile):
        with pytest.raises(NotImplementedError, match="at most 8192 rows"):
            fact(8193)
    with pytest.raises(NotImplementedError, match="CUDA devices only"):
        k.compile(8192)  # a served row count on a host entry: the device decline, not the row one
    if per_channel_row(numerics):
        ops = _empty_host_ops(numerics, 8192)
        ops["scale"] = (ops["scale"][0], torch.empty(8191, dtype=torch.float32))
        with pytest.raises(ValueError, match="activation_scale must be"):
            call_check(ops, **kw)


@pytest.mark.cpu_only_test
def test_declines_more_than_the_served_rows_and_an_unserved_geometry_by_name():
    with pytest.raises(NotImplementedError, match="at most 8192 rows"):
        call_check(_empty_host_ops(C_OUT2, 8193))
    ops = _host_ops()
    ops["weight"] = from_codes(torch.zeros(4096, 2048, dtype=torch.uint8))
    with pytest.raises(NotImplementedError, match="out features 4096, in features 2048"):
        call_check(ops)
    with pytest.raises(ValueError, match=r"weight must be \[4608, 8192\]"):
        call_check(_host_ops(), geometry=G_IN)


@pytest.mark.cpu_only_test
def test_declines_an_unserved_compute_capability_by_name():
    ops = _host_ops()
    for cc in ((9, 0), (12, 0), (8, 0), (11, 0)):
        with pytest.raises(NotImplementedError, match=rf"10\.x.*{cc[0]}\.{cc[1]}"):
            call_check(ops, device_cc=cc)
    for cc in ((10, 0), (10, 3), (10, 7)):
        assert call_check(ops, device_cc=cc) == 3
    assert not entry.cc_supported(None) and entry.cc_supported((10, 3))


@pytest.mark.cpu_only_test
def test_declines_cpu_operands_when_no_capability_is_given():
    with pytest.raises(NotImplementedError, match="CUDA tensors only"):
        call_check(_host_ops(), device_cc=None)


@pytest.mark.cpu_only_test
def test_binding_check_requires_every_operand_on_the_given_device():
    ops = _host_ops()
    with pytest.raises(ValueError, match="the entry's"):
        entry.check_binding(ops["weight"], ops["activation"], ops["scale"], ops["out"], device="cuda:0" if torch.cuda.is_available() else "meta")


@pytest.mark.cpu_only_test
def test_binding_declines_a_flat_weight_misaligned_operands_and_operands_on_two_devices():
    """The remaining rows of the binding table: a weight that is not 2-D when no geometry is given, an activation and a scale that do
    not start at an aligned address, and -- without an entry's device -- operands that do not share the weight's device."""
    ops = _host_ops()
    with pytest.raises(ValueError, match=r"weight must be \[out features, in features\]"):
        entry.check_binding(ops["weight"].reshape(-1), ops["activation"], ops["scale"], ops["out"])
    odd_activation = from_codes(torch.zeros(3 * 2048 + 1, dtype=torch.uint8))[1:].view(3, 2048)
    with pytest.raises(ValueError, match="activation must start at a 32-byte aligned address"):
        call_check(dict(ops, activation=odd_activation))
    odd_scale = torch.frombuffer(bytearray(16), dtype=torch.float32, count=1, offset=1)
    assert odd_scale.data_ptr() % 4
    with pytest.raises(ValueError, match="scale must start at a 4-byte aligned address"):
        call_check(dict(ops, scale=odd_scale))
    elsewhere = torch.empty(3, 2048, dtype=E4M3, device="meta")
    with pytest.raises(ValueError, match="weight's .*activation is on meta"):
        entry.check_binding(ops["weight"], elsewhere, ops["scale"], ops["out"])


def _pair_ops(numerics=None, rows=3):
    """Host operands of a per-channel-row class (``(5120, 6144)`` split 2 unless given): zero codes -- the binding checks read
    metadata only -- the two scale vectors and ``out``."""
    g = (C_5K2R if numerics is None else numerics).GEOM
    return dict(
        weight=from_codes(torch.zeros(g.OUT_FEATURES, g.IN_FEATURES, dtype=torch.uint8)),
        activation=from_codes(torch.zeros(rows, g.IN_FEATURES, dtype=torch.uint8)),
        weight_scale=torch.ones(g.OUT_FEATURES),
        activation_scale=torch.ones(rows),
        out=torch.zeros(rows, g.OUT_FEATURES, dtype=torch.bfloat16),
    )


def _empty_pair_ops(rows):
    """The per-channel-row operands of :func:`_pair_ops` at a row count whose bytes no check reads (uninitialised host storage)."""
    ops = _empty_host_ops(C_5K2R, rows)
    weight_scale, activation_scale = ops.pop("scale")
    return dict(ops, weight_scale=weight_scale, activation_scale=activation_scale)


def call_pair_check(ops, device_cc=(10, 3), **kw):
    return entry.check_support(ops["weight"], ops["activation"], scale_of(ops), ops["out"], device_cc=device_cc, scale_form=PER_CHANNEL_ROW, **kw)


def _odd_fp32(elements):
    """``elements`` fp32 values whose storage starts one byte past a 4-byte boundary."""
    odd = torch.frombuffer(bytearray(4 * elements + 16), dtype=torch.float32, count=elements, offset=1)
    assert odd.data_ptr() % 4
    return odd


@pytest.mark.cpu_only_test
def test_per_channel_row_operands_pass_the_host_checks_in_every_served_shape():
    """The pair in the shapes the form serves: ``weight_scale`` as ``[N]`` and as the column ``[N, 1]``; ``activation_scale`` as
    ``[rows]``, as the column ``[rows, 1]`` and as a LONGER column ``[R, 1]``, ``R > rows`` (a row quantiser's own scale buffer: the
    first ``rows`` elements are the call's) -- at every served compute capability, with and without the geometry given, the pair as a
    tuple or a list."""
    ops = _pair_ops(rows=5)
    assert call_pair_check(ops) == 5 and call_pair_check(ops, geometry=G_5K) == 5
    assert call_pair_check(dict(ops, weight_scale=ops["weight_scale"].reshape(-1, 1))) == 5, "weight_scale as [N, 1]"
    for longer in (5, 6, 32, 40):
        assert call_pair_check(dict(ops, activation_scale=torch.ones(longer, 1))) == 5, f"activation_scale as [{longer}, 1] at 5 rows"
    as_list = [ops["weight_scale"], ops["activation_scale"]]
    assert entry.check_support(ops["weight"], ops["activation"], as_list, ops["out"], device_cc=(10, 3), scale_form=PER_CHANNEL_ROW) == 5
    for cc in ((10, 0), (10, 3), (10, 7)):
        assert call_pair_check(ops, device_cc=cc) == 5
    for cc in ((9, 0), (12, 0)):
        with pytest.raises(NotImplementedError, match=rf"10\.x.*{cc[0]}\.{cc[1]}"):
            call_pair_check(ops, device_cc=cc)
    wide = _pair_ops(C_14K1R, 32)
    assert call_pair_check(wide) == 32 and call_pair_check(wide, geometry=G_14K) == 32
    with pytest.raises(ValueError, match=r"weight must be \[34816, 5120\]"):
        call_pair_check(wide, geometry=G_34K)


@pytest.mark.cpu_only_test
def test_scale_is_what_the_scale_form_says():
    """``scale`` under ``scale_form="per_channel_row"`` is a pair -- anything else is a ``TypeError`` that names the pair; in the
    per-tensor form a pair is today's ``TypeError`` (``scale`` must be a tensor).  A geometry the given form does not serve is
    declined by the binding checks too, by the forms that serve it; a word outside the vocabulary by value."""
    ops = _pair_ops()
    one, two = ops["weight_scale"], ops["activation_scale"]
    for bad in (one, (one,), (one, two, two), None, 1.0, dict(weight_scale=one, activation_scale=two).keys()):
        with pytest.raises(TypeError, match=r"scale must be \(weight_scale, activation_scale\) under scale_form='per_channel_row', got "):
            entry.check_support(ops["weight"], ops["activation"], bad, ops["out"], device_cc=(10, 3), scale_form=PER_CHANNEL_ROW)
    per_tensor = _host_ops()
    with pytest.raises(TypeError, match="scale must be a torch.Tensor, got tuple"):
        call_check(dict(per_tensor, scale=(per_tensor["scale"], per_tensor["scale"])))
    with pytest.raises(
        NotImplementedError, match=r"serves out features 8192, in features 2048 under scale_form 'per_tensor'.* got scale_form 'per_channel_row'"
    ):
        call_pair_check(_pair_ops(C_OUT2))
    narrow = _pair_ops(C_10K2R, 1)
    with pytest.raises(NotImplementedError, match=r"under scale_form 'per_channel_row'.* got scale_form 'per_tensor'"):
        call_check(dict(narrow, scale=torch.ones(1)))
    with pytest.raises(ValueError, match="scale_form must be one of"):
        entry.check_binding(ops["weight"], ops["activation"], (one, two), ops["out"], scale_form="per_row")


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "mutation, exc, token",
    [
        (lambda o: o.update(weight_scale=o["weight_scale"].double()), TypeError, r"weight_scale must be torch\.float32 .*got torch\.float64"),
        (lambda o: o.update(activation_scale=o["activation_scale"].to(torch.bfloat16)), TypeError, r"activation_scale must be torch\.float32"),
        (lambda o: o.update(weight_scale=1.0), TypeError, "weight_scale must be a torch.Tensor"),
        (lambda o: o.update(activation_scale=None), TypeError, "activation_scale must be a torch.Tensor"),
        (lambda o: o.update(weight_scale=o["weight_scale"][:-1]), ValueError, r"weight_scale must be \[5120\] or \[5120, 1\] .*got \(5119,\)"),
        (lambda o: o.update(weight_scale=o["weight_scale"].reshape(1, -1)), ValueError, r"weight_scale must be \[5120\] or \[5120, 1\]"),
        (lambda o: o.update(weight_scale=torch.ones(())), ValueError, r"weight_scale must be \[5120\] or \[5120, 1\]"),
        (lambda o: o.update(activation_scale=torch.ones(2)), ValueError, r"activation_scale must be \[3\], or \[R, 1\] with R >= 3 .*got \(2,\)"),
        (lambda o: o.update(activation_scale=torch.ones(4)), ValueError, r"activation_scale must be \[3\], or \[R, 1\] with R >= 3"),
        (lambda o: o.update(activation_scale=torch.ones(2, 1)), ValueError, r"activation_scale must be \[3\], or \[R, 1\] with R >= 3"),
        (lambda o: o.update(activation_scale=torch.ones(1, 3)), ValueError, r"activation_scale must be \[3\], or \[R, 1\] with R >= 3"),
        (lambda o: o.update(activation_scale=torch.ones(())), ValueError, r"activation_scale must be \[3\]"),
        (
            lambda o: o.update(weight_scale=torch.ones(2 * 5120)[::2]),
            NotImplementedError,
            r"contiguous operands; weight_scale has shape \(5120,\) and strides \(2,\)",
        ),
        (
            lambda o: o.update(activation_scale=torch.ones(8, 2)[:, :1]),
            NotImplementedError,
            r"contiguous operands; activation_scale has shape \(8, 1\) and strides \(2, 1\)",
        ),
        (lambda o: o.update(weight_scale=_odd_fp32(5120)), ValueError, "weight_scale must start at a 4-byte aligned address"),
        (lambda o: o.update(activation_scale=_odd_fp32(3)), ValueError, "activation_scale must start at a 4-byte aligned address"),
        (lambda o: o.update(weight_scale=torch.empty(5120, device="meta")), ValueError, "weight's .*weight_scale is on meta"),
        (lambda o: o.update(activation_scale=torch.empty(3, device="meta")), ValueError, "weight's .*activation_scale is on meta"),
        (lambda o: o.update(activation=o["activation"][:0], activation_scale=o["activation_scale"][:0], out=o["out"][:0]), ValueError, "rows must be"),
        (lambda o: o.update(**_empty_pair_ops(rows=8193)), NotImplementedError, "at most 8192 rows"),
        (lambda o: o.update(out=o["out"][:2]), ValueError, "out must be exactly"),
        (lambda o: o.update(weight=o["weight"].view(torch.uint8)), TypeError, "weight must be"),
    ],
)
def test_per_channel_row_typed_declines_name_the_operand(mutation, exc, token):
    ops = _pair_ops()
    mutation(ops)
    with pytest.raises(exc, match=token):
        call_pair_check(ops)


@pytest.mark.cpu_only_test
def test_per_channel_row_declines_a_scale_vector_that_shares_bytes_with_out():
    """The two operands the overlap check covers, against the bytes the launch writes (``out``), over the elements the kernel READS:
    all ``N`` of ``weight_scale``, the first ``rows`` of ``activation_scale``.  One store holds ``out`` and the candidates, so every
    case is exact to the byte: a vector that shares its last (or its first) element with ``out`` is a ``ValueError`` naming the
    operand and ``out``; a vector that only touches ``out`` is served; and an ``activation_scale`` buffer whose elements PAST ``rows``
    lie inside ``out`` is served too (they are never read)."""
    rows, n = 3, G_5K.OUT_FEATURES
    ops = _pair_ops(rows=rows)
    lead = 2 * n  # fp32 elements in front of out
    span = rows * n // 2  # the fp32 elements out's bytes cover (two bf16 elements each)
    store = torch.zeros(lead + span + 2 * n)
    out = store[lead : lead + span].view(torch.bfloat16).view(rows, n)
    assert out.data_ptr() == store.data_ptr() + 4 * lead and out.data_ptr() % 32 == 0 and out.is_contiguous()
    ops["out"] = out

    def check(**scales):
        return call_pair_check(dict(ops, **scales))

    # weight_scale: N elements that end right at out's first byte, one element into it, and the mirror at out's end
    assert check(weight_scale=store[lead - n : lead]) == rows and check(weight_scale=store[lead + span : lead + span + n]) == rows
    for first in (lead - n + 1, lead, lead + span - n, lead + span - 1):
        with pytest.raises(ValueError, match=rf"weight_scale must not overlap out: the {n} fp32 elements read of it share bytes with the \[{rows}, {n}\] out"):
            check(weight_scale=store[first : first + n])
    assert check(weight_scale=store[lead - n : lead].reshape(n, 1)) == rows
    with pytest.raises(ValueError, match="weight_scale must not overlap out"):
        check(weight_scale=store[lead - n + 1 : lead + 1].reshape(n, 1))
    # activation_scale: its first `rows` elements
    assert check(activation_scale=store[lead - rows : lead]) == rows and check(activation_scale=store[lead + span : lead + span + rows]) == rows
    for first in (lead - rows + 1, lead, lead + span - 1):
        with pytest.raises(
            ValueError, match=rf"activation_scale must not overlap out: the {rows} fp32 elements read of it share bytes with the \[{rows}, {n}\] out"
        ):
            check(activation_scale=store[first : first + rows])
    # a longer buffer: only the elements past `rows` lie inside out -- served; one read element inside out -- declined
    assert check(activation_scale=store[lead - rows : lead - rows + 8].reshape(8, 1)) == rows
    with pytest.raises(ValueError, match="activation_scale must not overlap out"):
        check(activation_scale=store[lead - rows + 1 : lead - rows + 9].reshape(8, 1))
    # the per-tensor form's operands are not checked: the same store, a one-element scale inside out
    per_tensor = dict(weight=ops["weight"], activation=ops["activation"], scale=store[lead : lead + 1], out=out)
    assert entry.check_support(per_tensor["weight"], per_tensor["activation"], per_tensor["scale"], per_tensor["out"], device_cc=(10, 3)) == rows


NEG_VIEW_CELLS = [("per_tensor", name) for name in ("weight", "activation", "scale", "out")] + [
    (PER_CHANNEL_ROW, name) for name in ("weight", "activation", "weight_scale", "activation_scale", "out")
]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("scale_form, name", NEG_VIEW_CELLS, ids=[f"{scale_form}-{name}" for scale_form, name in NEG_VIEW_CELLS])
def test_declines_a_view_whose_lazy_negative_bit_is_set(scale_form, name):
    """A launch reads and writes the bytes at an operand's address, and the values of a view with torch's lazy negative bit are the
    NEGATION of those bytes: the kernel would read the opposite sign of such an input, and the caller would read the opposite sign of
    what the launch stored into such an ``out``.  Every operand of both scale forms declines the view by name, in front of the compile
    and the launch (the entry owns no buffer: nothing is allocated either way); the tensor of the same address, shape, strides and
    dtype without the bit is served, and so is the view resolved to a tensor of its own.  The fp32 scale operands that bind one
    element take the view a public operation returns -- ``.imag`` of a conjugated complex tensor: the per-tensor ``scale``, and
    ``activation_scale`` at one row.  That view of more than one element is not contiguous and no complex dtype has E4M3 or bf16
    parts, so ``weight_scale`` and the other operands take the bit from the view operation behind it."""
    chanrow = scale_form == PER_CHANNEL_ROW
    public = name in ("scale", "activation_scale")
    rows = 1 if public else 3
    numerics = C_5K2R if chanrow else C_OUT2
    ops = _pair_ops(numerics, rows) if chanrow else _host_ops(numerics.GEOM, rows)
    if public:
        z = torch.ones((1, 1), dtype=torch.complex64)
        plain, lazy = torch.view_as_real(z)[..., 1], z.conj().imag
    else:
        plain = ops[name]
        lazy = torch._neg_view(plain)
    assert lazy.is_neg() and not lazy.is_conj() and not plain.is_neg() and lazy.is_contiguous()
    assert (lazy.data_ptr(), lazy.dtype, lazy.shape, lazy.stride()) == (plain.data_ptr(), plain.dtype, plain.shape, plain.stride())
    served, declined = dict(ops, **{name: plain}), dict(ops, **{name: lazy})
    check = call_pair_check if chanrow else call_check

    def bind(o):
        return entry.check_binding(o["weight"], o["activation"], scale_of(o), o["out"], scale_form=scale_form)

    assert bind(served) == rows and check(served, device_cc=(10, 0)) == rows, "the same bytes without the bit"
    if plain.dtype != E4M3:  # torch does not negate E4M3: a view of it with the bit cannot even be read back
        plain.fill_(0.5)
        assert torch.equal(lazy.float(), -plain.float()), "the view's values are the negation of the stored ones"
        resolved = lazy.resolve_neg()
        assert not resolved.is_neg() and bind(dict(ops, **{name: resolved})) == rows, "the view resolved to a tensor of its own"
    pattern = rf"without the lazy negative bit \(.*\); {name} has is_neg\(\) set"
    with pytest.raises(NotImplementedError, match=pattern):
        bind(declined)
    with pytest.raises(NotImplementedError, match=pattern):
        check(declined, device_cc=(10, 0))
    k = build("cpu", numerics)
    with pytest.raises(NotImplementedError, match=pattern):
        launch(k, declined, declined["out"])
    assert not k.compiled and k._kernel_module is None, "declined in front of the compile and the launch"
    with pytest.raises(NotImplementedError, match="CUDA devices only"):  # the checks passed: the next gate is the device's
        launch(k, served, served["out"])


def _class_kw(numerics):
    """The constructor keywords of a served class."""
    return dict(geometry=numerics.GEOM, split_k=numerics.SPLIT_K, scale_form=numerics.SCALE_FORM)


def _modelled_cuda_entry(monkeypatch, readings, cc=(10, 3), **kw):
    """An entry for ``cuda:0`` on MODELLED part facts -- ``readings`` = (shared memory per SM, per-CTA opt-in, multiprocessors) and the
    compute capability -- so the declines of a part are reachable on any host; no device is touched (construction is host work)."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cc)
    monkeypatch.setattr(entry, "device_readings", lambda device: readings)
    return entry.Fp8ProjectionDecode("cuda:0", **kw)


def _launch_intercepted(monkeypatch):
    """``(stand-ins, entry, operands, the device's records)``: an entry for a modelled part whose launch at three rows is
    intercepted, with host operands that report the entry's device (no device)."""
    s = stand_ins(monkeypatch)
    k = _modelled_cuda_entry(monkeypatch, (233472, 232448, 152), geometry=G_OUT)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    host = _host_ops()
    ops = dict(zip(host, on_device(k.device, *host.values())))
    k.compiled[k.cfg_for(3)] = lambda *args: s.calls.append(("launch", int(args[-1])))
    k._kernel_module = types.SimpleNamespace(launch_args=lambda *args: args)
    return s, k, ops, init_order.pending_of(k.device)


@pytest.mark.cpu_only_test
def test_a_call_orders_its_launch_behind_a_pending_record_over_the_out_it_writes(monkeypatch):
    """The entry allocates nothing, but its ``out`` can be a buffer ANOTHER entry of the device allocated: it walks the
    device's records (``init_order.pending_of``).  The wiring, on stand-ins with the launch intercepted (no device): IN FRONT
    of the launch and on the LAUNCH stream, a call is ordered behind a pending record over the bytes of the ``out`` it writes
    and behind none over an operand it only reads; without a record nothing but the launch happens."""
    s, k, ops, records = _launch_intercepted(monkeypatch)

    def ordering_of_a_call(over=None):
        records.clear()
        event = s.Event(False)
        if over is not None:
            records[0] = (event, 7, over if isinstance(over, tuple) else spans_of((over,)))
        s.calls.clear()
        k(ops["weight"], ops["activation"], ops["scale"], ops["out"])
        return [c for c in s.calls if c[0] in ("wait_event", "launch")], [("wait_event", 100, event), ("launch", 100)]

    got, ordered = ordering_of_a_call(ops["out"])
    assert got == ordered, "a record over the out the launch writes"
    first, last = spans_of((ops["out"],))[0]
    for edge in ((first, first + 1), (last - 1, last)):  # a record over the first byte alone, and over the last
        got, ordered = ordering_of_a_call((edge,))
        assert got == ordered, f"a record over one end byte of out: {edge}"
    for name in ("weight", "activation", "scale"):
        assert ordering_of_a_call(ops[name])[0] == [("launch", 100)], f"{name} is only read"
    assert ordering_of_a_call()[0] == [("launch", 100)] and s.calls == [("launch", 100)], "without a record: the launch alone"


@pytest.mark.cpu_only_test
def test_a_device_without_a_record_costs_a_call_one_truth_test(monkeypatch):
    """The steady state, on stand-ins with the launch intercepted (no device): while the entry's device holds no record a
    call reads the truth of the device's records and nothing else of the ordering.  The ordering step and the range
    arithmetic raise here if they are entered, whatever the records of ANOTHER device hold."""
    s, k, ops, records = _launch_intercepted(monkeypatch)
    init_order.pending_of(torch.device("cuda", 6))[0] = (s.Event(False), 7, ((0, 1 << 62),))  # another device's, over every address
    assert not records and k.device != torch.device("cuda", 6)

    def entered(what):
        def raises(*args, **kwargs):
            raise AssertionError(f"{what} was entered without a record of the device")

        return raises

    for name in ("order_behind", "record", "span"):
        monkeypatch.setattr(init_order, name, entered(f"init_order.{name}"))
    k(ops["weight"], ops["activation"], ops["scale"], ops["out"])
    assert s.calls == [("launch", 100)], "without a record of the device: the launch alone"


@pytest.mark.cpu_only_test
def test_a_call_hands_the_compiled_entry_the_scale_slots_of_its_form(monkeypatch):
    """Host-only, the launch intercepted (no device).  The compiled entry takes three scale slots between ``out`` and the stream.  A
    per-tensor call fills the first with the one-element view of ``scale`` and passes ``None`` in the other two; a per-channel-row
    call passes ``None`` in the first and the two vectors as VIEWS of the caller's storage -- ``weight_scale`` flat ``[N]`` (a column
    ``[N, 1]`` included), ``activation_scale`` its first ``rows`` elements (a longer ``[R, 1]`` buffer included).  No slot of a form
    is ever bound to another operand."""
    stand_ins(monkeypatch)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())

    def intercepted(numerics, host, rows):
        k = _modelled_cuda_entry(monkeypatch, (233472, 232448, 152), **_class_kw(numerics))
        seen = []
        k.compiled[k.cfg_for(rows)] = lambda *args: seen.append(args)
        k._kernel_module = types.SimpleNamespace(launch_args=lambda *args: args)
        ops = dict(zip(host, on_device(k.device, *host.values())))
        assert launch(k, ops, ops["out"]) is ops["out"]
        (args,) = seen
        assert len(args) == 7 and int(args[-1]) == 100, "weight, activation, out, three scale slots, the stream"
        assert args[0].dtype == args[1].dtype == torch.uint8 and args[2] is ops["out"]
        return args[3:6]

    host = _host_ops(G_OUT, 3)
    alpha, weight_scale, activation_scale = intercepted(C_OUT2, host, 3)
    assert weight_scale is None and activation_scale is None
    assert tuple(alpha.shape) == (1,) and alpha.data_ptr() == host["scale"].data_ptr()
    pair = _pair_ops(rows=5)
    pair["weight_scale"] = torch.arange(5120, dtype=torch.float32).reshape(5120, 1)
    pair["activation_scale"] = torch.arange(32, dtype=torch.float32).reshape(32, 1)  # a longer buffer: the call's rows are its first five
    alpha, weight_scale, activation_scale = intercepted(C_5K2R, pair, 5)
    assert alpha is None, "the per-tensor slot of a per-channel-row launch"
    assert tuple(weight_scale.shape) == (5120,) and weight_scale.data_ptr() == pair["weight_scale"].data_ptr()
    assert tuple(activation_scale.shape) == (5,) and activation_scale.data_ptr() == pair["activation_scale"].data_ptr()
    assert activation_scale.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0] and weight_scale.is_contiguous() and activation_scale.is_contiguous()
    plain = _pair_ops(rows=5)
    _, weight_scale, activation_scale = intercepted(C_5K2R, plain, 5)
    assert weight_scale.data_ptr() == plain["weight_scale"].data_ptr() and tuple(activation_scale.shape) == (5,)


@pytest.mark.cpu_only_test
def test_a_call_of_a_token_grid_hands_the_row_extents_at_launch(monkeypatch):
    """Host-only, the launch intercepted (no device).  A call of more than 32 rows launches the token-grid rendering through the
    kernel module's ``token_grid_launch_args`` (the views that carry the row extents of ``out`` and ``activation_scale`` as run-time
    values); a call of up to 32 rows keeps ``launch_args``.  Same seven slots; ``activation_scale`` is its first ``rows`` elements."""
    stand_ins(monkeypatch)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    k = _modelled_cuda_entry(monkeypatch, (233472, 232448, 152), **_class_kw(C_5K2R))
    seen = []
    k.compiled[k.grid_cfg] = lambda *args: seen.append(("grid", args))
    k.compiled[k.cfg_for(32)] = lambda *args: seen.append(("one-tile", args))
    k._kernel_module = types.SimpleNamespace(launch_args=lambda *args: ("launch_args", *args), token_grid_launch_args=lambda *args: ("token_grid", *args))
    for rows, which, views in ((40, "grid", "token_grid"), (33, "grid", "token_grid"), (32, "one-tile", "launch_args")):
        host = _empty_pair_ops(rows)
        host["activation_scale"] = torch.arange(64, dtype=torch.float32).reshape(64, 1)  # a longer buffer: the call's rows are its first
        ops = dict(zip(host, on_device(k.device, *host.values())))
        seen.clear()
        assert k(ops["weight"], ops["activation"], (ops["weight_scale"], ops["activation_scale"]), ops["out"]) is ops["out"]
        ((rendering, args),) = seen
        assert rendering == which and args[0] == views and len(args) == 8 and int(args[-1]) == 100, (rows, rendering, args[0])
        assert args[3] is ops["out"] and args[4] is None and tuple(args[6].shape) == (rows,)
        assert args[6].data_ptr() == host["activation_scale"].data_ptr() and args[6].tolist() == [float(t) for t in range(rows)]


@pytest.mark.cpu_only_test
def test_the_launch_views_of_both_renderings_are_six_slots():
    """Host-only, the kernel module's own view functions over CPU tensors (nothing is compiled or launched; skipped where the DSL
    gate declines).  ``launch_args`` (the one-tile renderings) and ``token_grid_launch_args`` (the token grid) each return SIX
    slots in the order of their parameters: the views of the weight, the activation and ``out``, then the three scale slots --
    a view where the scale form has the operand, ``None`` where it has not.  Every view keeps its operand's shape."""
    msg = entry.dsl_error()
    if msg is not None:
        pytest.skip(msg)
    from cudnn.gemm.frost.projection_decode.kernel import fp8_projection_decode_e4m3 as kernel

    rows, out_features, in_features = 40, 128, 256  # the views read no geometry: small stand-in operands
    operands = (
        torch.zeros(out_features, in_features, dtype=torch.uint8),
        torch.zeros(rows, in_features, dtype=torch.uint8),
        torch.zeros(rows, out_features, dtype=torch.bfloat16),
    )
    per_tensor = (torch.ones(1), None, None)
    per_channel_row_scales = (None, torch.ones(out_features), torch.ones(rows))
    for scales in (per_tensor, per_channel_row_scales):
        for views in (kernel.launch_args, kernel.token_grid_launch_args):
            slots = views(*operands, *scales)
            assert isinstance(slots, tuple) and len(slots) == 6, (views.__name__, len(slots))
            assert all(slot is not None for slot in slots[:3]), views.__name__
            assert [slot is None for slot in slots[3:]] == [scale is None for scale in scales], views.__name__
            given = (*operands, *scales)
            assert [tuple(slot.shape) for slot in slots if slot is not None] == [tuple(t.shape) for t in given if t is not None], views.__name__


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("numerics", (C_IN4, C_34K4R), ids=cid)
def test_an_unserved_cuda_part_declines_at_construction_by_name(monkeypatch, numerics):
    for cc in ((12, 0), (9, 0), (8, 0)):
        with pytest.raises(NotImplementedError, match=rf"10\.x.*{cc[0]}\.{cc[1]}"):
            _modelled_cuda_entry(monkeypatch, (233472, 232448, 152), cc=cc, **_class_kw(numerics))
    for cc in ((10, 0), (10, 3), (10, 7)):
        assert _modelled_cuda_entry(monkeypatch, (233472, 232448, 152), cc=cc, **_class_kw(numerics)).device_cc == cc


@pytest.mark.cpu_only_test
def test_part_facts_decline_by_type_at_construction_and_the_pick_adapts_where_it_can(monkeypatch):
    """A part whose per-CTA opt-in cannot hold a one-stage CTA is the pick's ``NotImplementedError``; a GIVEN form the part cannot hold
    while the SM100-class reference part can is a ``NotImplementedError`` too (a part fact, not a knob error); on a part with 100 KB per
    SM the pick lowers the ring depth instead of declining, and every row count stays one wave."""
    with pytest.raises(NotImplementedError, match="does not serve this part: a one-stage CTA"):
        _modelled_cuda_entry(monkeypatch, (16 * 1024, 15 * 1024, 152), geometry=G_IN)
    with pytest.raises(NotImplementedError, match="does not serve this part at 1 rows"):
        _modelled_cuda_entry(monkeypatch, (100 * 1024, 99 * 1024, 152), geometry=G_IN, form=Form(STAGES=11))
    k = _modelled_cuda_entry(monkeypatch, (100 * 1024, 99 * 1024, 152), geometry=G_IN)
    assert k.readings == dict(SMEM_PER_SM_BYTES=100 * 1024, SMEM_OPTIN_BYTES=99 * 1024, SM_COUNT=152)
    assert (k.cfg_for(1).STAGES, k.cfg_for(9).STAGES, k.cfg_for(17).STAGES) == (4, 3, 2) and all(c.WAVES == 1 for c in k.cfgs.values())
    assert {c.SPLIT_K for c in k.cfgs.values()} == {4}, "a smaller part changes the form, never the split"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("numerics", (C_OUT2, C_5K2R), ids=cid)
def test_compile_declines_by_name_before_the_kernel_module_is_imported(monkeypatch, numerics):
    """The DSL gate at the plan-time compile of a CUDA entry: not installed, below the floor, and a cc 10.7 part with a DSL that has no
    ``sm_107a`` target -- each a ``NotImplementedError`` that names what is missing, raised before the kernel module is imported.  One
    class of each scale form."""
    from cudnn.frost import buffers

    k = _modelled_cuda_entry(monkeypatch, (233472, 232448, 152), **_class_kw(numerics))
    monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))
    with pytest.raises(NotImplementedError, match="not installed"):
        k.compile(1)
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.7.1")))
    with pytest.raises(NotImplementedError, match=r"4\.8\.0.*4\.7\.1|4\.7\.1.*4\.8\.0"):
        k.compile()
    rubin = _modelled_cuda_entry(monkeypatch, (233472, 232448, 212), cc=(10, 7), **_class_kw(numerics))
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: False)
    with pytest.raises(NotImplementedError, match="sm_107a"):
        rubin.compile(1)
    # the DSL knows the target but the compiler it is bound to does not (its CUDA 12 flavor on a cc 10.7 part)
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(entry, "dsl_compiler_version", lambda: (12, 9))
    with pytest.raises(NotImplementedError, match=r"compute capability 10\.7 needs .* CUDA 13\.4 or newer.*4\.8\.0.*compiles with CUDA 12\.9"):
        rubin.compile(1)
    assert not k.compiled and not rubin.compiled and k._kernel_module is None and rubin._kernel_module is None


@pytest.mark.cpu_only_test
def test_compiler_gate_is_per_part_and_never_declines_on_a_value_it_cannot_read(monkeypatch):
    """The compiler floor belongs to the part: the CUDA 12 flavor is declined on cc 10.7 only (cc 10.0 and cc 10.3 compile with it), a
    compiler at or above the floor passes, and a DSL that does not report its compiler is not declined."""
    assert entry.DSL_COMPILER_FLOORS == {(10, 7): (13, 4)}
    monkeypatch.setattr(entry, "dsl_compiler_version", lambda: (12, 9))
    assert entry.dsl_compiler_error((10, 0)) is None and entry.dsl_compiler_error((10, 3)) is None and entry.dsl_compiler_error(None) is None
    msg = entry.dsl_compiler_error((10, 7))
    assert "10.7" in msg and "13.4" in msg and "12.9" in msg and "nvidia-cutlass-dsl[cu13]" in msg
    for compiler in ((13, 3), (13, 0)):
        monkeypatch.setattr(entry, "dsl_compiler_version", lambda c=compiler: c)
        assert entry.dsl_compiler_error((10, 7)) is not None
    for compiler in ((13, 4), (13, 6), (14, 0), None):
        monkeypatch.setattr(entry, "dsl_compiler_version", lambda c=compiler: c)
        assert entry.dsl_compiler_error((10, 7)) is None, compiler


def test_compile_follows_the_gate_on_this_device():
    """On whatever cc 10.x device and DSL compiler this process has: when the gate passes, the plan-time compile succeeds; when it
    declines (the DSL's CUDA 12 compiler on a cc 10.7 part), ``compile`` raises that message as a ``NotImplementedError`` and nothing
    was traced -- the DSL's own refusal of the target is never what the caller sees."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    dev = torch.device("cuda", torch.cuda.current_device())
    cc = torch.cuda.get_device_capability(dev)
    if not entry.cc_supported(cc):
        pytest.skip(f"the FP8 projection decode kernel serves cc 10.x; this device is {cc[0]}.{cc[1]}")
    msg = entry.dsl_error(cc)
    k = entry.Fp8ProjectionDecode(dev, G_OUT)
    if msg is None:
        k.compile(1)
        assert k.cfg_for(1) in k.compiled
        return
    print(f"declined on this device: {msg}")
    with pytest.raises(NotImplementedError) as declined:
        k.compile(1)
    assert str(declined.value) == msg and not k.compiled and k._kernel_module is None


@pytest.mark.cpu_only_test
def test_host_entry_keeps_the_reference_readings_and_a_given_form_overrides_the_pick():
    k = entry.Fp8ProjectionDecode("cpu", G_IN)
    assert k.split_k == 4 and k.numerics == C_IN4 and k.form is None and k.device_cc is None
    assert not any(c.HOLD_TMEM for c in k.cfgs.values()) and entry.Fp8ProjectionDecode("cpu", G_IN, form=Form(HOLD_TMEM=True)).cfg_for(9).HOLD_TMEM
    assert k.cfg_for(9).FORM == Form(MMA_M=64, STAGES=7, TMEM_COLS=32, TOKEN_TILE=16, PREWAIT_WEIGHTS=True, HOLD_TMEM=False)
    assert k.readings == dict(SMEM_PER_SM_BYTES=233472, SMEM_OPTIN_BYTES=232448, SM_COUNT=152)
    assert (k.cfg_for(1).STAGES, k.cfg_for(4).STAGES, k.cfg_for(5).STAGES, k.cfg_for(32).STAGES) == (11, 11, 7, 7)
    assert sorted(k.cfgs) == list(range(1, 33)), "every served row count is resolved and validated at construction"
    given = entry.Fp8ProjectionDecode("cpu", G_IN, split_k=2, form=Form(MMA_M=128, STAGES=3, TOKEN_TILE=16))
    assert given.split_k == 2 and {c.MMA_M for c in given.cfgs.values()} == {128} and {c.STAGES for c in given.cfgs.values()} == {3}
    assert (given.cfg_for(1).TOKEN_TILE, given.cfg_for(16).TOKEN_TILE, given.cfg_for(17).TOKEN_TILE) == (16, 16, 32)  # the tile is a floor
    with pytest.raises(TypeError, match="Form"):
        entry.Fp8ProjectionDecode("cpu", G_IN, form=dict(STAGES=7))
    with pytest.raises(ValueError, match="17 stages exceed"):
        entry.Fp8ProjectionDecode("cpu", G_IN, form=Form(STAGES=17))
    with pytest.raises(NotImplementedError, match="validated"):
        entry.Fp8ProjectionDecode("cpu", G_OUT, split_k=4)
    with pytest.raises(NotImplementedError, match="CUDA devices only"):
        k.compile(1)
    with pytest.raises(NotImplementedError, match="CUDA devices only"):
        k.compile(33)  # a served row count (the token grid): the device decline of a host entry
    with pytest.raises(NotImplementedError, match="at most 8192 rows"):
        k.compile(8193)


@pytest.mark.cpu_only_test
def test_pdl_launch_knobs_default_off_and_the_release_follows_pdl():
    k = entry.Fp8ProjectionDecode("cpu", G_OUT)
    assert (k.pdl, k.pdl_release, k.cfg_for(1).PDL, k.cfg_for(1).PDL_RELEASE) == (False, False, False, False)
    k = entry.Fp8ProjectionDecode("cpu", G_OUT, pdl=True)
    assert (k.cfg_for(8).PDL, k.cfg_for(8).PDL_RELEASE) == (True, True)
    k = entry.Fp8ProjectionDecode("cpu", G_OUT, pdl=True, pdl_release=False)
    assert (k.cfg_for(8).PDL, k.cfg_for(8).PDL_RELEASE) == (True, False)
    k = entry.Fp8ProjectionDecode("cpu", G_OUT, pdl_release=True)
    assert (k.cfg_for(8).PDL, k.cfg_for(8).PDL_RELEASE) == (False, True)


@pytest.mark.cpu_only_test
def test_per_channel_row_entry_follows_the_dependent_launch_opt_out(monkeypatch):
    """Under ``CUDNN_FRONTEND_DISABLE_PDL`` an entry of the per-channel-row form built with ``pdl=True`` resolves every row count
    without the attribute and without the release -- so without the epilogue's own wait, which is traced under dependent launch
    only -- and its rendering is the plain one, symbol text included."""
    from cudnn.frost import pdl

    k = build("cpu", C_34K4R, pdl=True)
    assert all(c.PDL and c.PDL_RELEASE for c in k.cfgs.values()) and k.cfg_for(8).SYMBOL_TEXT.endswith("_w1h1p1q1v1")
    monkeypatch.setattr(pdl, "_SEEN", set())
    monkeypatch.setenv(pdl.ENV_DISABLE, "1")
    off = build("cpu", C_34K4R, pdl=True, pdl_release=True)
    assert not any(c.PDL or c.PDL_RELEASE for c in off.cfgs.values()) and off.cfg_for(8).SYMBOL_TEXT.endswith("_w1h1p0q0v1")
    assert all(off.key(rows) == build("cpu", C_34K4R).key(rows) for rows in range(1, kcfg.ONE_TILE_ROWS + 1))


@pytest.mark.cpu_only_test
def test_compile_key_is_plan_time_only():
    """One key per row count (a declared shape), stable across calls, the split and the launch knobs in it; nothing of a call's data."""
    k = entry.Fp8ProjectionDecode("cpu", G_IN)
    assert k.key(3) == k.key(3) and k.key(3) != k.key(4) and len({k.key(r) for r in range(1, 33)}) == 32
    assert k.key(3) == (k.cfg_for(3),) and k.key(3)[0].ROWS == 3 and k.key(3)[0].SPLIT_K == 4
    other = entry.Fp8ProjectionDecode("cpu", G_IN, split_k=2)
    assert other.key(3) != k.key(3) and entry.Fp8ProjectionDecode("cpu", G_IN, pdl=True).key(3) != k.key(3)
    hash(k.key(3))


# ---------------------------------------------------------------------------------------------------------------------------
# host-only: the launch facts (cudnn.frost.launch_facts) -- the symbol of the compiled rendering, the form as plain data, the launch shape
# ---------------------------------------------------------------------------------------------------------------------------
def _launch_arithmetic(cfg):
    """The launch of ``kernel/fp8_projection_decode_e4m3.py`` restated from the rendering's FIELDS and the shared-memory ledger: one
    thread block per weight tile along x, one per K slice along y for the one token tile that holds the rows; 256 threads; the
    reservation ``smem_bytes`` mirrors."""
    grid = (-(-cfg.GEOM.OUT_FEATURES // cfg.MMA_M), -(-cfg.ROWS // cfg.TOKEN_TILE) * cfg.SPLIT_K, 1)
    return (grid, (256, 1, 1), kcfg.smem_bytes(cfg.MMA_M, cfg.TOKEN_TILE, cfg.SPLIT_K, cfg.STAGES))


LAUNCH_FACT_ARMS = [
    dict(),
    dict(pdl=True),
    dict(form=Form(MMA_M=128, STAGES=4)),
    dict(form=Form(MMA_M=64, STAGES=2, TOKEN_TILE=16), pdl=True, pdl_release=False),
]
LAUNCH_FACT_ARM_IDS = ["pick", "pick-pdl", "form-m128-s4", "form-m64-s2-tile16-pdl"]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("numerics, arm", arm_cells(LAUNCH_FACT_ARMS, LAUNCH_FACT_ARM_IDS))
def test_launch_facts_equal_the_configuration_arithmetic_at_every_row_count(numerics, arm):
    """EVERY served row count, 1 .. 32, per served class and form arm (the pick, the pick under dependent launch, two given forms -- the
    128-row one at the classes that take that tile): the launch shape is the configuration arithmetic of the rendering ``cfg_for``
    returns -- its thread blocks are the rendering's ``CTAS`` -- and the form is that rendering's fields, the geometry nested: the
    rendering is the whole compile key, so nothing is added."""
    k = build("cpu", numerics, **class_arm(numerics, arm))  # a per-channel-row class takes a given form with the late release
    for rows in range(1, kcfg.ONE_TILE_ROWS + 1):
        cfg = k.cfg_for(rows)
        shape = k.launch_shape_for(rows)
        assert shape == _launch_arithmetic(cfg), (rows, shape)
        assert all(type(v) is int for v in (*shape.grid, *shape.block, shape.shared_memory)), shape
        assert shape.grid[0] * shape.grid[1] == cfg.CTAS and shape.grid[1] == numerics.SPLIT_K and shape.shared_memory <= cfg.SMEM_OPTIN_BYTES
        form = k.form_for(rows)
        assert form == asdict(cfg) and form["ROWS"] == rows and form["SPLIT_K"] == numerics.SPLIT_K, rows
        assert form["GEOM"] == dict(OUT_FEATURES=numerics.GEOM.OUT_FEATURES, IN_FEATURES=numerics.GEOM.IN_FEATURES)
        assert (form["PDL"], form["PDL_RELEASE"]) == (
            bool(arm.get("pdl")),
            bool(arm.get("pdl_release", arm.get("pdl"))),
        ), "the launch knobs are part of the form"
        assert {name: form[name] for name in ("MMA_M", "STAGES", "TOKEN_TILE", "TMEM_COLS", "PREWAIT_WEIGHTS", "HOLD_TMEM")} == asdict(cfg.FORM)
        assert form["SCALE_FORM"] == numerics.SCALE_FORM and (form["HOLD_TMEM"] is True or not per_channel_row(numerics)), rows


@pytest.mark.cpu_only_test
def test_launch_facts_follow_the_part(monkeypatch):
    """The same equality on modelled part facts: a part with 100 KB per SM lowers the ring depth of the pick, and the launch shape and
    the form follow the rendering the entry resolved for THAT part (its readings are fields of the form)."""
    k = _modelled_cuda_entry(monkeypatch, (100 * 1024, 99 * 1024, 152), geometry=G_IN)
    reference = entry.Fp8ProjectionDecode("cpu", G_IN)
    for rows in range(1, kcfg.ONE_TILE_ROWS + 1):
        assert k.launch_shape_for(rows) == _launch_arithmetic(k.cfg_for(rows)) and k.form_for(rows) == asdict(k.cfg_for(rows))
        assert k.launch_shape_for(rows).shared_memory < reference.launch_shape_for(rows).shared_memory, "a shallower ring on the smaller part"
    assert (k.form_for(1)["SMEM_PER_SM_BYTES"], k.form_for(1)["SMEM_OPTIN_BYTES"], k.form_for(1)["SM_COUNT"]) == (100 * 1024, 99 * 1024, 152)


@pytest.mark.cpu_only_test
def test_launch_shape_of_the_served_classes_at_the_recorded_forms():
    """The shapes a profiler recorded for launches on a cc 10.0 part, each form given explicitly on the reference readings: the three
    served classes at their stage counts (the device cell below repeats the comparison on whatever part runs it)."""
    for numerics, form, rows, want in (
        (C_IN4, Form(MMA_M=64, STAGES=11), 1, ((72, 4, 1), (256, 1, 1), 107904)),
        (C_IN4, Form(MMA_M=64, STAGES=7), 6, ((72, 4, 1), (256, 1, 1), 71040)),
        (C_IN2, Form(MMA_M=64, STAGES=8), 9, ((72, 2, 1), (256, 1, 1), 86400)),
        (C_OUT2, Form(MMA_M=64, STAGES=8), 1, ((128, 2, 1), (256, 1, 1), 76160)),
    ):
        k = entry.Fp8ProjectionDecode("cpu", numerics.GEOM, split_k=numerics.SPLIT_K, form=form)
        assert k.launch_shape_for(rows) == want, (numerics, form, rows)


@pytest.mark.cpu_only_test
def test_launch_shape_and_form_of_the_classes_run_as_written():
    """The pick of the four classes run as written on the reference readings: the grid is one row of thread blocks per K slice, the
    shared memory is the table row's footprint at the row count's token tile, and the form states the late tensor-memory release."""
    for numerics, rows, want in (
        (C_5K4, 6, ((80, 4, 1), (256, 1, 1), 71040)),
        (C_5K4, 9, ((80, 4, 1), (256, 1, 1), 84352)),
        (C_5K2, 6, ((80, 2, 1), (256, 1, 1), 103808)),
        (C_16K1, 1, ((128, 1, 1), (256, 1, 1), 139520)),
        (C_16K1, 32, ((128, 1, 1), (256, 1, 1), 164096)),
        (C_14K1, 6, ((112, 1, 1), (256, 1, 1), 139520)),
    ):
        k = entry.Fp8ProjectionDecode("cpu", numerics.GEOM, split_k=numerics.SPLIT_K)
        assert k.launch_shape_for(rows) == want, (cid(numerics), rows)
        form = k.form_for(rows)
        assert form["HOLD_TMEM"] is True and form["TMEM_COLS"] == 32 and form["SPLIT_K"] == numerics.SPLIT_K
        early = entry.Fp8ProjectionDecode("cpu", numerics.GEOM, split_k=numerics.SPLIT_K, form=Form(MMA_M=form["MMA_M"], STAGES=form["STAGES"]))
        assert early.launch_shape_for(rows) == want and early.form_for(rows)["HOLD_TMEM"] is False, "a given form is taken as given"


@pytest.mark.cpu_only_test
def test_launch_shape_and_form_of_the_per_channel_row_classes():
    """The pick of the five per-channel-row classes on the reference readings: one row of thread blocks per K slice, the table row's
    footprint at the row count's token tile, and a form that states the scale form and the late tensor-memory release -- plain data."""
    for numerics, rows, want in (
        (C_10K2R, 6, ((80, 2, 1), (256, 1, 1), 103808)),
        (C_14K1R, 6, ((112, 1, 1), (256, 1, 1), 139520)),
        (C_5K2R, 9, ((80, 2, 1), (256, 1, 1), 117120)),
        (C_34K4R, 1, ((544, 4, 1), (256, 1, 1), 71040)),
        (C_34K4R, 32, ((544, 4, 1), (256, 1, 1), 110976)),
        (C_17K2R, 17, ((80, 2, 1), (256, 1, 1), 143744)),
    ):
        k = build("cpu", numerics)
        assert k.launch_shape_for(rows) == want, (cid(numerics), rows)
        form = k.form_for(rows)
        assert form["SCALE_FORM"] == "per_channel_row" and form["HOLD_TMEM"] is True and form["TMEM_COLS"] == 32 and form["SPLIT_K"] == numerics.SPLIT_K
        assert json.loads(json.dumps(form)) == form and form == asdict(k.cfg_for(rows))
    assert build("cpu", C_5K2).form_for(9)["SCALE_FORM"] == "per_tensor"


@pytest.mark.cpu_only_test
def test_symbol_text_names_the_rendering_of_a_class_run_as_written():
    """``Cfg.SYMBOL_TEXT``: empty for the classes whose symbol names the weight's shape only; for every other class a text of at most 41
    characters of ``[a-z0-9_]`` (the DSL drops other characters from a symbol) that differs whenever a field the kernel depends on
    differs -- across the classes, the 32 row counts, the dependent-launch knobs and the form arms -- and does not move with the
    part's readings.  The kernel's name is 49 characters, so the text ends inside the first 100 characters of the symbol."""
    assert kcfg.SHAPE_SYMBOL_CLASSES == {C_IN4, C_IN2, C_OUT2}
    for numerics in (C_IN4, C_IN2, C_OUT2):
        for arm in (dict(), dict(pdl=True), dict(form=Form(MMA_M=128, STAGES=4))):
            k = entry.Fp8ProjectionDecode("cpu", numerics.GEOM, split_k=numerics.SPLIT_K, **arm)
            assert {k.cfg_for(rows).SYMBOL_TEXT for rows in range(1, 33)} == {""}
    kernel_name = "cudnn_kernel_cutlass_frost_fp8_projection_decode_"
    arms = [dict(), dict(pdl=True), dict(pdl=True, pdl_release=False), dict(pdl_release=True)]
    arms += [dict(form=Form(MMA_M=m, STAGES=g)) for m, g in ((64, 7), (64, 8), (128, 4))]
    arms += [
        dict(form=Form(MMA_M=64, STAGES=7, HOLD_TMEM=True)),
        dict(form=Form(MMA_M=64, STAGES=7, TMEM_COLS=64)),
        dict(form=Form(MMA_M=64, STAGES=7, TOKEN_TILE=16)),
    ]
    arms += [dict(form=Form(MMA_M=64, STAGES=7, PREWAIT_WEIGHTS=False), pdl=True)]
    texts = {}
    for numerics in AS_WRITTEN:
        for arm in arms:
            k = entry.Fp8ProjectionDecode("cpu", numerics.GEOM, split_k=numerics.SPLIT_K, **arm)
            for rows in range(1, 33):
                cfg = k.cfg_for(rows)
                text = cfg.SYMBOL_TEXT
                assert text and len(text) <= 41 and len(kernel_name) + len(text) <= 100 and set(text) <= set("abcdefghijklmnopqrstuvwxyz0123456789_"), text
                rendering = replace(cfg, SMEM_PER_SM_BYTES=0, SMEM_OPTIN_BYTES=0, SM_COUNT=0)  # everything of the compile key but the part
                assert texts.setdefault(text, rendering) == rendering, f"two renderings share the text {text}"
                assert replace(cfg, SM_COUNT=64, SMEM_PER_SM_BYTES=1 << 20).SYMBOL_TEXT == text
    assert len(texts) == len({r for r in texts.values()}) > 4 * 32 * 6
    cfg = entry.Fp8ProjectionDecode("cpu", G_16K, split_k=1, pdl=True).cfg_for(6)
    assert cfg.SYMBOL_TEXT == "n16384k5120s1r6_m128g8t8c32_w1h1p1q1"
    assert entry.Fp8ProjectionDecode("cpu", G_5K, split_k=2, form=Form(MMA_M=64, STAGES=11)).cfg_for(8).SYMBOL_TEXT == "n5120k6144s2r8_m64g11t8c32_w1h0p0q0"


@pytest.mark.cpu_only_test
def test_symbol_text_of_the_per_channel_row_form_ends_in_its_token():
    """A rendering of the per-channel-row form carries the per-tensor text of the same fields with the form token ``v1`` behind the
    four switches: at most 43 characters of ``[a-z0-9_]``, one text per rendering across the five classes, the 32 row counts, the
    dependent-launch knobs and the form arms (the 128-row arm at the split-1 class, the one class of the form that takes that tile),
    unmoved by the part's readings.  The kernel's name is 49 characters and one separator
    follows the text, so the token ends inside the first 100 characters of the symbol at the widest text the fields allow
    (49 + 43 + 1).  Classes of the two forms that share geometry and split differ in the token alone, so they never share a symbol."""
    kernel_name = "cudnn_kernel_cutlass_frost_fp8_projection_decode_"
    assert len(kernel_name) == 49 and 49 + 43 + 1 <= 100
    arms = [dict(), dict(pdl=True), dict(pdl=True, pdl_release=False), dict(pdl_release=True)]
    arms += [dict(form=Form(MMA_M=m, STAGES=g, HOLD_TMEM=True)) for m, g in ((64, 7), (64, 8), (128, 4))]
    arms += [
        dict(form=Form(MMA_M=64, STAGES=7, TMEM_COLS=64, HOLD_TMEM=True)),
        dict(form=Form(MMA_M=64, STAGES=7, TOKEN_TILE=16, HOLD_TMEM=True)),
        dict(form=Form(MMA_M=64, STAGES=7, PREWAIT_WEIGHTS=False, HOLD_TMEM=True), pdl=True),
    ]
    texts = {}
    for numerics in CHANNEL_ROW_CLASSES:
        for arm in arms:
            if not takes(numerics, arm):  # the 128-row tile at a split above one: declined by name, no rendering
                continue
            k = build("cpu", numerics, **arm)
            for rows in range(1, 33):
                cfg = k.cfg_for(rows)
                text = cfg.SYMBOL_TEXT
                assert text.endswith("v1") and len(text) <= 43 and set(text) <= set("abcdefghijklmnopqrstuvwxyz0123456789_"), text
                assert len(kernel_name) + len(text) + 1 <= 100
                assert text[:-2] == replace(cfg, SCALE_FORM=kcfg.SCALE_PER_TENSOR).SYMBOL_TEXT, "the per-tensor text of the same fields, then the token"
                rendering = replace(cfg, SMEM_PER_SM_BYTES=0, SMEM_OPTIN_BYTES=0, SM_COUNT=0)  # everything of the compile key but the part
                assert texts.setdefault(text, rendering) == rendering, f"two renderings share the text {text}"
                assert replace(cfg, SM_COUNT=64, SMEM_PER_SM_BYTES=1 << 20).SYMBOL_TEXT == text
    assert len(texts) == len({r for r in texts.values()}) > 5 * 32 * 6
    for chanrow, tensor in ((C_14K1R, C_14K1), (C_5K2R, C_5K2)):
        for arm in (dict(), dict(pdl=True)):
            a, b = build("cpu", chanrow, **arm), build("cpu", tensor, **arm)
            for rows in range(1, 33):
                assert a.cfg_for(rows).SYMBOL_TEXT == b.cfg_for(rows).SYMBOL_TEXT + "v1" and a.key(rows) != b.key(rows)
                assert replace(a.cfg_for(rows), SCALE_FORM=kcfg.SCALE_PER_TENSOR) == b.cfg_for(rows), "the scale form is the only field that differs"
    assert build("cpu", C_14K1R, pdl=True).cfg_for(1).SYMBOL_TEXT == "n14336k5120s1r1_m128g8t8c32_w1h1p1q1v1"
    assert build("cpu", C_10K2R).cfg_for(10).SYMBOL_TEXT == "n5120k10240s2r10_m64g11t16c32_w1h1p0q0v1"


@pytest.mark.cpu_only_test
def test_launch_facts_are_plain_fresh_and_decline_an_unserved_row_count():
    """The facts are plain data, a fresh object per call (a caller's edit reaches nothing of the entry) and the entry's typed declines
    for a row count outside 1 .. 8,192."""
    k = entry.Fp8ProjectionDecode("cpu", G_IN, pdl=True)
    form = k.form_for(9)
    assert json.loads(json.dumps(form)) == form and type(form) is dict and type(form["GEOM"]) is dict
    form["PDL"], form["GEOM"]["OUT_FEATURES"] = "edited", 0
    assert k.form_for(9)["PDL"] is True and k.form_for(9)["GEOM"]["OUT_FEATURES"] == 4608 and k.cfg_for(9).GEOM.OUT_FEATURES == 4608
    for fact in (k.kernel_symbols_for, k.form_for, k.launch_shape_for):
        for rows in (0, -1, 1.0, "1", None, True):
            with pytest.raises(ValueError, match="rows must be a positive int"):
                fact(rows)
        with pytest.raises(NotImplementedError, match="at most 8192 rows"):
            fact(8193)
        for served in (32, 33, 8192):
            fact(served)


class _CompiledStandIn:
    """What the entry keeps per compile key, as far as the launch facts read it: a compiled DSL host function carries ``kernel_info``,
    keyed by the symbols of the kernels it launches."""

    def __init__(self, *symbols):
        self.kernel_info = {symbol: {} for symbol in symbols}


@pytest.mark.cpu_only_test
def test_kernel_symbol_is_that_of_the_rendering_compiled_for_the_row_count():
    """Host-only, with stand-ins in the entry's compile cache: nothing compiled -> an empty tuple; a row count names the symbol of ITS
    compiled rendering only (one rendering per row count; two renderings of one geometry share a symbol in practice, which is why the
    form, not the symbol, tells them apart); a compiled object that does not expose its kernels is the typed decline, never a guess."""
    k = entry.Fp8ProjectionDecode("cpu", G_IN)
    assert all(k.kernel_symbols_for(rows) == () for rows in range(1, kcfg.ONE_TILE_ROWS + 1))
    shared = "cudnn_kernel_cutlass_frost_fp8_projection_decode_o460881921819210_0"
    k.compiled[k.cfg_for(3)] = _CompiledStandIn(shared)
    assert k.kernel_symbols_for(3) == (shared,) and k.kernel_symbols_for(4) == () and k.kernel_symbols_for(1) == ()
    k.compiled[k.cfg_for(9)] = _CompiledStandIn(shared)
    assert k.kernel_symbols_for(9) == k.kernel_symbols_for(3) == (shared,) and k.form_for(9) != k.form_for(3), "one symbol, two forms"
    k.compiled[k.cfg_for(3)] = object()
    with pytest.raises(NotImplementedError, match="the FP8 projection decode kernel: the installed CuTe DSL .* does not expose the kernel symbols"):
        k.kernel_symbols_for(3)


@pytest.mark.cpu_only_test
def test_dsl_gate_names_the_version_and_the_missing_layer(monkeypatch):
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.7.1")))
    assert "4.8.0" in entry.dsl_error() and "4.7.1" in entry.dsl_error()
    monkeypatch.setattr(buffers, "_DSL_STATE", (False, None))
    assert "not installed" in entry.dsl_error()
    # a DSL that clears the floor but does not provide the layer the kernel is written on: a decline that names the missing piece
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "9.9.9")))
    monkeypatch.setattr(entry, "DSL_LAYER", (("cutlass_layer_that_does_not_exist", ("x",)),))
    assert "cutlass_layer_that_does_not_exist" in entry.dsl_error() and "9.9.9" in entry.dsl_error()
    monkeypatch.setattr(entry, "DSL_LAYER", (("os", ("path", "no_such_name_in_this_layer")),))
    assert "no_such_name_in_this_layer" in entry.dsl_error() and "does not export" in entry.dsl_error()
    monkeypatch.setattr(entry, "DSL_LAYER", (("os", ("path",)),))
    assert entry.dsl_error() is None


@pytest.mark.cpu_only_test
def test_installed_dsl_provides_the_layer_or_declines_by_name():
    """On the installed DSL the gate either passes (every probed name imports) or returns a message; it never raises."""
    msg = entry.dsl_error()
    assert msg is None or isinstance(msg, str)
    names = [n for _, ns in entry.DSL_LAYER for n in ns]
    assert len(names) == len(set(names)) and "kernel" in names and "tma_load" in names and "LayoutEnum" in names


@pytest.mark.cpu_only_test
def test_layer_probe_covers_the_shim_of_the_moved_dsl_names(monkeypatch):
    """The kernel module binds the DSL names that moved between releases through ``cudnn._cutlass_compat``.  The probe imports that shim,
    so a DSL on which it does not import is a decline by name before the kernel module is imported, never an ``ImportError`` out of
    ``compile``."""
    from cudnn.frost import buffers

    shim = [row for row in entry.DSL_LAYER if row[0] == "cudnn._cutlass_compat"]
    assert shim == [("cudnn._cutlass_compat", ("LayoutEnum",))]
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "9.9.9")))
    monkeypatch.setattr(entry, "DSL_LAYER", tuple(shim))
    monkeypatch.setitem(sys.modules, "cudnn._cutlass_compat", None)  # the import system raises for a None entry
    msg = entry.dsl_error()
    assert msg is not None and "cudnn._cutlass_compat" in msg and "9.9.9" in msg and "does not import" in msg
    k = _modelled_cuda_entry(monkeypatch, (233472, 232448, 152), geometry=G_OUT)
    with pytest.raises(NotImplementedError, match=r"cudnn\._cutlass_compat"):
        k.compile(1)
    assert not k.compiled and k._kernel_module is None


@pytest.mark.cpu_only_test
def test_layer_probe_names_the_exports_the_per_channel_row_form_binds(monkeypatch):
    """The names the per-channel-row scale step binds -- the coordinate tensor of the output tile and the clamp of a padding row's
    scale index -- are part of the layer probe: on a DSL that does not export one of them the gate declines by that name, before
    the kernel module is imported, at a per-tensor entry and at a per-channel-row one alike (one module holds both forms)."""
    layer = dict(entry.DSL_LAYER)
    assert {"local_tile", "make_identity_tensor"} <= set(layer["cutlass.cute"]) and "min" in layer["cutlass"]
    msg = entry.dsl_error()
    if msg is not None:
        pytest.skip(msg)
    import cutlass
    import cutlass.cute as cute

    for module, name in ((cute, "make_identity_tensor"), (cutlass, "min")):
        with monkeypatch.context() as patched:
            patched.delattr(module, name)
            msg = entry.dsl_layer_error()
            assert msg is not None and module.__name__ in msg and f"does not export {name}" in msg, msg
            for numerics in (C_OUT2, C_5K2R):
                k = _modelled_cuda_entry(patched, (233472, 232448, 152), **_class_kw(numerics))
                with pytest.raises(NotImplementedError, match=f"does not export {name}"):
                    k.compile(1)
                assert not k.compiled and k._kernel_module is None
        assert entry.dsl_layer_error() is None


@pytest.mark.cpu_only_test
def test_kernel_module_reads_no_deprecated_name_off_a_dsl_module():
    """Every name the kernel module imports from a DSL module or reads off one resolves on the installed DSL without a
    ``DeprecationWarning``, unless the layer probe names it.  The DSL keeps a moved name as a warning alias for some releases and then
    drops it; a kernel that still reads the alias raises from inside the trace on that release, at every row count, where the entry
    promises a decline by name."""
    msg = entry.dsl_error()
    if msg is not None:
        pytest.skip(msg)
    from cudnn.gemm.frost.projection_decode.kernel import fp8_projection_decode_e4m3 as kernel

    reads = set()
    for node in ast.walk(ast.parse(Path(kernel.__file__).read_text())):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module.startswith("cutlass"):
            reads |= {(node.module, alias.name, node.lineno) for alias in node.names}
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            owner = vars(kernel).get(node.value.id)
            if isinstance(owner, types.ModuleType) and owner.__name__.startswith("cutlass"):
                reads.add((owner.__name__, node.attr, node.lineno))
    assert len(reads) > 20, "the scan found the kernel module's DSL reads"
    probed = {(module, name) for module, names in entry.DSL_LAYER for name in names}
    flagged = []
    for module, name, line in sorted(reads):
        if (module, name) in probed:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            try:
                getattr(importlib.import_module(module), name)
            except (DeprecationWarning, AttributeError) as e:
                flagged.append(f"line {line}: {module}.{name}: {type(e).__name__}: {e}")
    assert not flagged, flagged


@pytest.mark.cpu_only_test
def test_cudnn_level_export_resolves_to_the_entry():
    assert cudnn.Fp8ProjectionDecode is entry.Fp8ProjectionDecode
    gemm, pkg = importlib.import_module("cudnn.gemm"), importlib.import_module("cudnn.gemm.frost.projection_decode")
    assert gemm.Fp8ProjectionDecode is entry.Fp8ProjectionDecode and gemm.ProjectionGeometry is Geometry and gemm.ProjectionForm is Form
    assert pkg.Fp8ProjectionDecode is entry.Fp8ProjectionDecode and pkg.Geometry is Geometry and pkg.Form is Form
    assert "Fp8ProjectionDecode" in cudnn._LAZY_OPTIONAL_IMPORTS and "Fp8ProjectionDecode" in cudnn._OPTIONAL_DEPENDENCY_INSTALL_HINTS
    assert {"Fp8ProjectionDecode", "ProjectionGeometry", "ProjectionForm"} <= set(gemm.__all__)


# Child interpreters.  A child is a fresh process: nothing of this process's import setup carries over, so ``import cudnn`` there is the
# installed package, while this process may run the entry from a source tree laid over that package (this directory's conftest).  A
# child that imports the entry therefore runs CHILD_TREE first -- the same overlay, with the source directory THIS process loaded the
# entry from -- and every child prints the files it loaded on ``LOADED`` lines, which the parent compares with its own (test/AGENTS.md,
# "Confirm you are testing the code you edited").  Without the overlay a child would test the installed package, whatever tree that is.
SOURCE_CUDNN = str(Path(entry.__file__).parents[3])  # <...>/cudnn of <...>/cudnn/gemm/frost/projection_decode/<the entry module>
KERNEL_FILE = str(Path(kcfg.__file__).with_name("fp8_projection_decode_e4m3.py"))
CHILD_TREE = f"""
import importlib, os
for name in ("cudnn", "cudnn.gemm"):
    package, source = importlib.import_module(name), os.path.join({SOURCE_CUDNN!r}, *name.split(".")[1:])
    if source not in package.__path__:
        package.__path__.insert(0, source)
"""


def loaded_files(stdout):
    """``{name: file}`` of the ``LOADED <name> <file>`` lines a child printed."""
    return dict(line.split(" ", 2)[1:] for line in stdout.splitlines() if line.startswith("LOADED "))


# ---------------------------------------------------------------------------------------------------------------------------
# device (compute capability 10.x)
# ---------------------------------------------------------------------------------------------------------------------------
_ENTRIES = {}
_OPS = {}


def _entry(dev, numerics, **kw):
    key = (str(dev), numerics, tuple(sorted(kw.items(), key=lambda kv: kv[0])))
    if key not in _ENTRIES:
        _ENTRIES[key] = build(dev, numerics, **kw)
    return _ENTRIES[key]


def _ops(dev, what, kind="random", seed=0, integer=False):
    """32-row operands on the device, built once per (kind, seed); a call uses the first ``rows`` rows.  ``what``: a geometry (the
    per-tensor form: one fp32 ``scale``) or a served class -- a per-channel-row class brings ``weight_scale`` and one
    ``activation_scale`` per row; a per-tensor class shares its geometry's set."""
    if isinstance(what, Numerics) and not per_channel_row(what):
        what = what.GEOM
    key = (str(dev), what, kind, seed, integer)
    if key not in _OPS:
        _OPS[key] = integer_operands(what, 32, dev, seed) if integer else make_operands(what, 32, dev, seed, kind)
    return _OPS[key]


def _run(k, ops, rows, out=None):
    """One launch of the first ``rows`` rows of an operand set (each row with its own scale in the per-channel-row form)."""
    out = new_out(k.geometry, rows, ops["weight"].device) if out is None else out
    got = launch(k, take_rows(ops, slice(0, rows)), out)
    assert got is out
    return out


@pytest.mark.usefixtures("settled_records")
def test_warm_launch_into_another_entrys_pending_output_waits_for_its_initialization():
    """The records are the DEVICE's, not an entry's.  The bf16 output of a ``cudnn.AddNormQuantDecode`` entry is taken with
    ``outputs`` on a side stream that is parked behind a delay kernel, under deterministic algorithms (torch fills it there),
    and passed as the ``out`` of a WARM projection launch on the original stream: the launch is ordered behind that fill
    although the host does not wait.  Unordered, the fill lands on the projection's bytes."""
    from cudnn.norm.frost.add_norm_quant_decode import AddNormQuantDecode

    dev = device_or_skip()
    rows, numerics = 7, kcfg.Numerics(G_5K, 4)
    k, ops = _entry(dev, numerics), _ops(dev, G_5K)
    want = _run(k, ops, rows).clone()  # the warm-up: the bytes of a ready caller-owned out
    torch.cuda.synchronize()
    other = AddNormQuantDecode(dev, G_5K.OUT_FEATURES, 1e-6, add=False, bf16=True, quant=None)
    warm_fills(dev, torch.bfloat16)
    taken = {}

    def allocate():
        with deterministic_fill():
            taken.update(other.outputs(rows))

    pending = park(pooled(dev, lambda: torch.empty(rows, G_5K.OUT_FEATURES, dtype=torch.bfloat16, device=dev)), allocate)
    out = _run(k, ops, rows, taken["out"])
    assert not pending.query(), "the call did not overlap the pending work (or it waited on the host)"
    torch.cuda.synchronize()
    assert_same_bytes(out, want, "a warm projection into the pending output of another entry")


def test_entry_on_another_device_launches_there_and_keeps_the_callers_device_current():
    """An entry built for a device that is NOT the caller's current one compiles and launches on ITS device and leaves the caller's
    current device as it found it: on the first call (compile + launch), on a warm call, and on a side stream of the entry's device
    entered while the caller's device is current.  The operand views of a launch are built under the entry's device, like the launch
    itself.  The bytes are those of the same call made with the entry's device current.  Needs two CUDA devices the kernel serves."""
    dev = device_or_skip()
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    other = torch.device("cuda", (dev.index + 1) % torch.cuda.device_count())
    cc = torch.cuda.get_device_capability(other)
    if not entry.cc_supported(cc) or entry.dsl_error(cc) is not None:
        pytest.skip(f"the second CUDA device ({other}, compute capability {cc[0]}.{cc[1]}) is not one the kernel serves")
    rows = 5
    ops = make_operands(G_OUT, rows, other, seed=77, kind="wide")
    with torch.cuda.device(other):  # the reference: the same call with the entry's device current
        want = _run(entry.Fp8ProjectionDecode(other, G_OUT), ops, rows).clone()
        torch.cuda.synchronize(other)
    assert torch.cuda.current_device() == dev.index
    k = entry.Fp8ProjectionDecode(other, G_OUT)  # built, compiled and launched while the CALLER's device is current
    assert k.device == other
    first = _run(k, ops, rows)  # the first call: compile + launch
    assert torch.cuda.current_device() == dev.index, "the first call (compile + launch) left the entry's device current"
    assert first.device == other
    assert_same_bytes(first, want, "the first call on the entry's device")
    warm = _run(k, ops, rows)  # a warm call: the launch alone
    assert torch.cuda.current_device() == dev.index, "a warm call left the entry's device current"
    assert_same_bytes(warm, want, "a warm call on the entry's device")
    mine = new_out(G_OUT, rows, other)
    side = torch.cuda.Stream(device=other)
    side.wait_stream(torch.cuda.current_stream(other))  # the operands and the fill were produced on the entry's device's current stream
    with torch.cuda.stream(side):  # the entry's device current, ``side`` its current stream ...
        with torch.cuda.device(dev):  # ... then the caller's device current again: ``side`` stays the entry's device's current stream
            _run(k, ops, rows, mine)
            assert torch.cuda.current_device() == dev.index, "a launch on a side stream of the entry's device left that device current"
    torch.cuda.current_stream(other).wait_stream(side)
    assert_same_bytes(mine, want, "the side-stream launch on the entry's device")
    assert torch.cuda.current_device() == dev.index
    assert torch.empty(1, device="cuda").device == dev, "the caller's next default-device allocation landed on another device"


@pytest.mark.parametrize("kind", ("random", "wide", "structured"))
@pytest.mark.parametrize("rows", (1, 2, 3, 8, 9, 16, 17, 24, 32))
@pytest.mark.parametrize("numerics", CLASSES, ids=cid)
def test_matches_the_fp64_reference_within_the_bound(numerics, rows, kind):
    dev = device_or_skip()
    ops = _ops(dev, numerics, kind)
    out = _run(_entry(dev, numerics), ops, rows)
    torch.cuda.synchronize()
    assert out.shape == (rows, numerics.GEOM.OUT_FEATURES) and out.dtype == torch.bfloat16
    # the bound of the class's scale form; the per-channel-row band asserts its domain on these operands before it compares
    ratio, bad = error_over_reference(out, take_rows(ops, slice(0, rows)), numerics.SPLIT_K)
    print(f"{cid(numerics)} rows {rows} {kind}: max |out - ref| / bound = {ratio:.4f}; non-finite mismatches {bad}")
    assert bad == 0, f"{bad} elements are non-finite where the reference is finite (or the reverse)"
    assert ratio <= 1.0, f"max |out - ref| / bound = {ratio:.4f} > 1"


@pytest.mark.parametrize("rows", (1, 8, 9, 17, 32))
@pytest.mark.parametrize("numerics", CLASSES, ids=cid)
def test_exact_integer_operands_write_the_host_bytes(numerics, rows):
    """Integer operands: every partial sum is exact in fp32 in any order, so the bytes are the host's -- with a power-of-two scale
    (per-tensor) one cast, round to nearest even, no double rounding, no dropped low-order partial; with ARBITRARY scales per weight
    row and per activation row (per-channel-row) the host's fp32 arithmetic in the kernel's order: the scale product first, the
    scaled sum, the cast.  Zero tolerance."""
    dev = device_or_skip()
    ops = _ops(dev, numerics, integer=True)
    out = _run(_entry(dev, numerics), ops, rows)
    torch.cuda.synchronize()
    want, exact = host_bytes(take_rows(ops, slice(0, rows)))
    assert float(exact.abs().max()) < 2**24
    assert_same_bytes(out.cpu(), want, f"{cid(numerics)} rows {rows}")


@pytest.mark.parametrize("numerics", CLASSES, ids=cid)
def test_cast_rounds_ties_to_even(numerics):
    """Sums on bf16 ties: 514 lies midway between 512 and 516 and 518 between 516 and 520; nearest-even writes 512 and 520 (truncation
    would write 512 and 516), mirrored for the negative sums."""
    dev = device_or_skip()
    g = numerics.GEOM
    w = torch.zeros(g.OUT_FEATURES, g.IN_FEATURES)
    x = torch.zeros(2, g.IN_FEATURES)
    x[0, :8], x[0, 8] = 8.0, 2.0  # 8 x 8 x 8 = 512, plus 2 x {1, 3}
    w[0, :8], w[0, 8] = 8.0, 1.0  # 514
    w[1, :8], w[1, 8] = 8.0, 3.0  # 518
    w[2], w[3] = -w[0], -w[1]
    x[1] = -x[0]
    ops = dict(weight=w.to(dev).to(E4M3), activation=x.to(dev).to(E4M3), **constant_scale(numerics, 2, dev, 1.0))
    out = _run(_entry(dev, numerics), ops, 2).float().cpu()
    assert out[0, :4].tolist() == [512.0, 520.0, -512.0, -520.0] and out[1, :4].tolist() == [-512.0, -520.0, 512.0, 520.0]
    assert int((out[:, 4:] != 0).sum()) == 0


@pytest.mark.parametrize("numerics", CLASSES, ids=cid)
def test_edge_rows_zero_nan_and_overflow(numerics):
    """Zero rows write zeros; a NaN code in ONE activation row makes that row NaN and leaves every other row's bytes as in the clean run; a
    NaN code in one weight row makes that output column NaN; a sum past the bf16 range is an infinity of the sum's sign."""
    dev = device_or_skip()
    g = numerics.GEOM
    k = _entry(dev, numerics)
    base = _ops(dev, numerics, "random")
    clean = _run(k, base, 9).clone()
    codes = base["activation"][:9].view(torch.uint8).clone()
    codes[2] = 0  # +0 everywhere
    codes[5] = 0x80  # -0 everywhere
    codes[7, 4097 % g.IN_FEATURES] = NAN_CODE
    ops = dict(take_rows(base, slice(0, 9)), activation=from_codes(codes))  # the clean run's scales, row for row
    out = _run(k, ops, 9)
    torch.cuda.synchronize()
    assert int((out[2].float() != 0).sum()) == 0 and int((out[5].float() != 0).sum()) == 0, "zero rows"
    assert bool(torch.isnan(out[7].float()).all()), "the row holding a NaN code"
    for t in (0, 1, 3, 4, 6, 8):
        assert_same_bytes(out[t], clean[t], f"row {t} beside a NaN row")
    wcodes = base["weight"].view(torch.uint8).clone()
    wcodes[11, 3] = NAN_CODE | 0x80
    out = _run(k, dict(base, weight=from_codes(wcodes)), 9)
    torch.cuda.synchronize()
    assert bool(torch.isnan(out[:, 11].float()).all()) and int(torch.isnan(out.float()).sum()) == 9, "the output column of a NaN weight row"
    # overflow: the largest code everywhere with one sign pattern, a scale that takes the product past the bf16 range
    big_w = torch.full((g.OUT_FEATURES, g.IN_FEATURES), MAX_CODE, dtype=torch.uint8)
    big_w[1::2] |= 0x80
    big_x = torch.full((1, g.IN_FEATURES), MAX_CODE, dtype=torch.uint8)
    ops = dict(weight=from_codes(big_w).to(dev), activation=from_codes(big_x).to(dev), **constant_scale(numerics, 1, dev, 1.0e30))
    out = _run(k, ops, 1).float()
    assert bool(torch.isinf(out).all()) and bool((out[0, 0::2] > 0).all()) and bool((out[0, 1::2] < 0).all())


@pytest.mark.parametrize("numerics", CLASSES, ids=cid)
def test_extreme_and_subnormal_codes_write_the_host_bytes(numerics):
    """Edge rows whose every partial sum is exact in fp32 in any order, byte for byte against the host: the largest code everywhere
    (the largest accumulator the format can reach), the largest code with alternating signs (exact cancellation: zeros), subnormal
    codes (1 .. 7 units of 2^-9) with and without alternating signs, the smallest magnitude and the largest negative subnormal --
    against weight rows of the largest code (both signs) and of subnormal codes.  Each row holds one family of codes, so every product
    of a (row, weight row) pair is a small integer multiple of one unit and every sum stays below 2^24 units."""
    dev = device_or_skip()
    g = numerics.GEOM
    n, kdim = g.OUT_FEATURES, g.IN_FEATURES
    ki = torch.arange(kdim)
    alternate = ((ki % 2) << 7).to(torch.uint8)  # + - + - along K
    subnormal = (1 + ki % 7).to(torch.uint8)  # codes 1 .. 7
    largest = torch.full((kdim,), MAX_CODE, dtype=torch.uint8)
    x = torch.stack([largest, largest | alternate, subnormal, subnormal | alternate, torch.full_like(largest, 0x01), torch.full_like(largest, 0x87)])
    w = torch.empty(n, kdim, dtype=torch.uint8)
    w[0::4], w[1::4], w[2::4], w[3::4] = largest, largest | 0x80, subnormal.flip(0), subnormal | alternate
    ops = dict(weight=from_codes(w).to(dev), activation=from_codes(x).to(dev), **constant_scale(numerics, x.shape[0], dev, 2.0**-6))
    out = _run(_entry(dev, numerics), ops, x.shape[0]).cpu()
    torch.cuda.synchronize()
    want, exact = host_bytes(ops)  # a power-of-two scale in either form: the scaled sum is exact, one cast
    assert bool(torch.isfinite(want.float()).all()) and float(exact.abs().max()) == 448.0 * 448.0 * kdim
    assert int((want[2:].float() != 0).sum()) > 0.75 * want[2:].numel(), "the subnormal rows of the host result are not a zero test"
    assert_same_bytes(out, want, f"{cid(numerics)} extreme and subnormal codes")
    assert int((out[1, 0::4].float() != 0).sum()) == 0 and int((out[1, 1::4].float() != 0).sum()) == 0, "exact cancellation"


@pytest.mark.parametrize("numerics", CLASSES, ids=cid)
def test_rows_past_the_call_and_the_inputs_stay_untouched(numerics):
    """``out`` as the first rows of a taller buffer: the rows past the call keep their sentinel; the operands hold their bytes."""
    dev = device_or_skip()
    g = numerics.GEOM
    k = _entry(dev, numerics)
    ops = _ops(dev, numerics, "random")
    before = {name: t.clone() for name, t in ops.items()}
    tall = torch.full((40, g.OUT_FEATURES), 7.0, dtype=torch.bfloat16, device=dev)
    for rows in (1, 5, 9, 17, 32):
        tall.fill_(7.0)
        _run(k, ops, rows, out=tall[:rows])
        torch.cuda.synchronize()
        assert int((tall[rows:] != 7.0).sum()) == 0, f"rows past {rows} were written"
        assert_same_bytes(tall[:rows], _run(k, ops, rows), f"rows {rows} into a taller buffer")
    for name, t in ops.items():
        assert torch.equal(t.view(torch.uint8), before[name].view(torch.uint8)), f"{name} was modified"


FORM_ARMS = [
    dict(form=Form(MMA_M=64, STAGES=2)),
    dict(form=Form(MMA_M=64, STAGES=3)),
    dict(form=Form(MMA_M=64, STAGES=7)),
    dict(form=Form(MMA_M=64, STAGES=8)),
    dict(form=Form(MMA_M=128, STAGES=4)),
    dict(form=Form(MMA_M=64, STAGES=4, TMEM_COLS=64)),
    dict(form=Form(MMA_M=64, STAGES=7, TMEM_COLS=128)),
    dict(form=Form(MMA_M=64, STAGES=8, TOKEN_TILE=16)),
    dict(form=Form(MMA_M=64, STAGES=6, TOKEN_TILE=32)),
    dict(form=Form(MMA_M=64, STAGES=4, PREWAIT_WEIGHTS=False), pdl=True),
    dict(form=Form(MMA_M=64, STAGES=7, HOLD_TMEM=True)),
    dict(form=Form(MMA_M=64, STAGES=7, HOLD_TMEM=True), pdl=True),
    dict(pdl=True),
    dict(pdl=True, pdl_release=False),
    dict(pdl_release=True),
]
FORM_ARM_IDS = [",".join(f"{k}={v}" for k, v in arm.items()).replace("Form", "") for arm in FORM_ARMS]


@pytest.mark.parametrize("numerics, arm", arm_cells(FORM_ARMS, FORM_ARM_IDS))
def test_performance_arms_write_the_default_bytes(numerics, arm):
    """No performance knob changes a byte: ring depths from two stages up (two to nine CTAs per SM), the wider weight tile, more tensor-memory
    columns, a token tile wider than the rows need, the weight loader waiting too, the tensor memory held until its registers are
    consumed, the dependent-launch attribute and the release.  One cell per class and arm the class takes: the per-channel-row
    classes with more than one K slice decline the wider weight tile by name and have no cell of that arm."""
    dev = device_or_skip()
    ops = _ops(dev, numerics, "wide")
    default, other = _entry(dev, numerics), _entry(dev, numerics, **class_arm(numerics, arm))  # per-channel-row: the late release only
    for rows in (1, 4, 5, 8, 9, 16, 17, 32):
        want = _run(default, ops, rows)
        torch.cuda.synchronize()
        got = _run(other, ops, rows)
        torch.cuda.synchronize()
        assert_same_bytes(got, want, f"{cid(numerics)} rows {rows} arm {arm}")


@pytest.mark.parametrize("numerics", CLASSES, ids=cid)
def test_a_row_alone_writes_the_bytes_it_writes_in_a_batch(numerics):
    """Batch invariance at a fixed split, for EVERY served row count (each is its own rendering) and so across the three token tiles: row
    ``t`` of an R-row call equals the same row launched alone, R = 2 .. 32."""
    dev = device_or_skip()
    k = _entry(dev, numerics)
    ops = _ops(dev, numerics, "wide")
    alone = torch.empty(32, numerics.GEOM.OUT_FEATURES, dtype=torch.bfloat16, device=dev)
    for t in range(32):
        launch(k, take_rows(ops, slice(t, t + 1)), alone[t : t + 1])  # the row with its own scale
    torch.cuda.synchronize()
    for rows in range(2, 33):
        out = _run(k, ops, rows)
        torch.cuda.synchronize()
        assert_same_bytes(out, alone[:rows], f"{cid(numerics)}: {rows} rows against each row alone")
    assert len(k.compiled) == 32, "every served row count was compiled and launched"
    perm = torch.arange(31, -1, -1, device=dev)
    assert_same_bytes(_run(k, take_rows(ops, perm), 32), alone[perm], f"{cid(numerics)}: the reversed batch")


@pytest.mark.parametrize("pair", ((C_IN4, C_IN2), (C_5K4, C_5K2)), ids=lambda pair: cid(pair[0])[:-2])
def test_split_is_a_byte_class_and_each_class_replays(pair):
    """Another split is another fp32 association: both splits of one geometry stay inside the reference bound and each replays bitwise;
    the number of elements on which they differ is printed, never asserted."""
    dev = device_or_skip()
    ops = _ops(dev, pair[0].GEOM, "wide")
    outs = {}
    for numerics in pair:
        k = _entry(dev, numerics)
        outs[numerics] = _run(k, ops, 24)
        assert_same_bytes(_run(k, ops, 24), outs[numerics], f"{cid(numerics)} replay")
        ratio, bad = error_over_bound(outs[numerics], dict(ops, activation=ops["activation"][:24]), numerics.SPLIT_K)
        assert ratio <= 1.0 and bad == 0
    differing = int((raw(outs[pair[0]]) != raw(outs[pair[1]])).sum())
    print(f"{pair[0].GEOM.describe()}: split 4 against split 2 at 24 rows: {differing} of {outs[pair[0]].numel()} elements differ")


# ---------------------------------------------------------------------------------------------------------------------------
# device: the per-channel-row scale form -- bytes where the kernel's arithmetic is exact, ties to the per-tensor classes
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("pair", ((C_5K2R, C_5K2), (C_14K1R, C_14K1)), ids=lambda pair: cid(pair[0]))
def test_constant_scales_write_the_bytes_of_the_per_tensor_entry(pair):
    """Constant vectors ``weight_scale == w0`` and ``activation_scale == x0`` make every element's scale the ONE fp32 value
    ``fp32(w0 * x0)``: the per-channel-row entry then writes the bytes of the per-tensor entry of the same geometry and split called
    with that value -- at every token tile, on operands with rounding in every sum.  (``w0 * x0`` is not exact in fp32 here, so a
    kernel that formed the product in another precision would differ.)"""
    dev = device_or_skip()
    chanrow, tensor = pair
    assert (chanrow.GEOM, chanrow.SPLIT_K) == (tensor.GEOM, tensor.SPLIT_K)
    base = _ops(dev, tensor.GEOM, "wide")
    w0, x0 = torch.tensor(0.0123456789, dtype=torch.float32), torch.tensor(0.00987654321, dtype=torch.float32)
    product = w0 * x0  # one fp32 multiply, as the kernel forms it
    assert float(product) != float(w0.double() * x0.double()), "the scale product of this cell is exact: it would not tell fp32 from fp64"
    per_tensor = dict(base, scale=product.reshape(1).to(dev))
    per_row = dict(
        weight=base["weight"],
        activation=base["activation"],
        weight_scale=torch.full((chanrow.GEOM.OUT_FEATURES,), float(w0), dtype=torch.float32, device=dev),
        activation_scale=torch.full((32,), float(x0), dtype=torch.float32, device=dev),
    )
    for rows in (1, 8, 9, 16, 17, 32):
        want = _run(_entry(dev, tensor), per_tensor, rows)
        got = _run(_entry(dev, chanrow), per_row, rows)
        torch.cuda.synchronize()
        assert_same_bytes(got, want, f"{cid(chanrow)} rows {rows}: constant scales against the per-tensor entry")


def test_one_scale_moved_changes_its_row_or_its_column_only():
    """``activation_scale[t]`` scales row ``t`` and nothing else; ``weight_scale[n]`` scales column ``n`` and nothing else: with one
    element moved, every other row (column) keeps its bytes and the moved one changes."""
    dev = device_or_skip()
    numerics, rows, t, n = C_10K2R, 9, 4, 1234
    k = _entry(dev, numerics)
    ops = take_rows(_ops(dev, numerics, "random"), slice(0, rows))
    base = _run(k, ops, rows).clone()
    moved_row = ops["activation_scale"].clone()
    moved_row[t] *= 1.5
    out = _run(k, dict(ops, activation_scale=moved_row), rows)
    torch.cuda.synchronize()
    others = [r for r in range(rows) if r != t]
    assert_same_bytes(out[others], base[others], "the rows whose scale did not move")
    assert int((raw(out[t]) != raw(base[t])).sum()) > numerics.GEOM.OUT_FEATURES // 2, "the row whose scale moved"
    moved_column = ops["weight_scale"].clone()
    moved_column[n] *= 1.5
    out = _run(k, dict(ops, weight_scale=moved_column), rows)
    torch.cuda.synchronize()
    keep = torch.ones(numerics.GEOM.OUT_FEATURES, dtype=torch.bool, device=dev)
    keep[n] = False
    assert_same_bytes(out[:, keep], base[:, keep], "the columns whose scale did not move")
    assert int((raw(out[:, n]) != raw(base[:, n])).sum()) > rows // 2, "the column whose scale moved"


def test_scale_product_is_formed_first():
    """The association ``s * (ws * xs)``.  On exact-integer operands the host searches, per column of one row, a weight scale for
    which ``(s * ws) * xs`` rounds to ANOTHER bf16 value (a bounded seeded search; the cell asserts it found a clear number of such
    columns before it launches).  The kernel writes the bytes of ``s * (ws * xs)`` -- so it differs from the other association exactly
    where the host's two values differ."""
    dev = device_or_skip()
    numerics, rows, columns = C_5K2R, 3, 96
    ops = take_rows(_ops(dev, numerics, integer=True), slice(0, rows))
    exact = (ops["activation"].float().double() @ ops["weight"].float().double().t()).cpu()
    assert float(exact.abs().max()) < 2**24
    weight_scale = ops["weight_scale"].clone().cpu()
    row_scale = ops["activation_scale"][1].cpu()
    weight_scale[:columns], found = association_scales(exact[1, :columns], row_scale)
    ops = dict(ops, weight_scale=weight_scale.to(dev))
    want, _ = host_bytes(ops)
    other = ((exact.float() * ops["weight_scale"].cpu().reshape(1, -1)) * ops["activation_scale"].cpu().reshape(-1, 1)).to(torch.bfloat16)
    differing = raw(want) != raw(other)
    assert int(found.sum()) >= columns // 4 and bool(differing[1, :columns][found].all()), "the search found no columns that tell the two associations apart"
    out = _run(_entry(dev, numerics), ops, rows).cpu()
    assert_same_bytes(out, want, "s * (ws * xs)")
    assert torch.equal(raw(out) != raw(other), differing), "the kernel differs from (s * ws) * xs exactly where the host's two associations differ"
    print(f"{cid(numerics)}: {int(differing.sum())} of {differing.numel()} elements tell the two associations apart ({int(found.sum())} searched)")


@pytest.mark.parametrize("numerics", EDGE_SCALE_CLASSES, ids=cid)
def test_edge_scales_write_the_host_bytes(numerics):
    """Scales outside the reference band's domain, byte for byte against the host's fp32 arithmetic in the kernel's order
    (:func:`host_bytes`) on operands whose every sum is an exact integer -- never through the band.  Nine rows (the 16-row token
    tile: seven padding columns read the clamped scale), one scale each: +0 and -0 (the zero written has the sign
    ``sign(s) * sign(ws) * sign(xs)``; a NaN where the weight scale is an infinity), the row quantiser's floor ``0x36924925``, a scale
    whose product with every ordinary weight scale is SUBNORMAL (rounded absolutely, kept), a scale that takes the scaled sum past
    the bf16 range (an infinity of the product's sign: no saturation), +inf and -inf (infinities, and a NaN where the sum or the
    weight scale is zero), a NaN, and one ordinary row.  The weight scales alternate in sign, two are zeros of either sign and one is
    an infinity.  A NaN is compared by position.  The operands and their set-up checks are :func:`edge_scale_operands`."""
    dev = device_or_skip()
    ops, want = edge_scale_operands(_ops(dev, numerics, integer=True))
    out = _run(_entry(dev, numerics), ops, ops["activation"].shape[0])
    torch.cuda.synchronize()
    assert_same_bytes_nan_by_position(out.cpu(), want, f"{cid(numerics)}: edge scales")


@pytest.mark.parametrize("rows", (5, 9, 17))
def test_activation_scale_longer_than_the_rows_reads_its_first_rows(rows):
    """``activation_scale`` as a row quantiser's own scale buffer: ``[R, 1]`` with ``R = 32 > rows``.  The call writes the bytes of the
    call with the ``[rows]`` vector, whatever the elements past ``rows`` hold -- a NaN, then a large negative value: they are never
    read into a stored element (a padding column of the token tile reads the last valid scale)."""
    dev = device_or_skip()
    numerics = C_5K2R
    k = _entry(dev, numerics)
    ops = take_rows(_ops(dev, numerics, "wide"), slice(0, rows))
    want = launch(k, ops, new_out(numerics.GEOM, rows, dev)).clone()
    for sentinel in (float("nan"), -3.0e38):
        buffer = torch.full((32, 1), sentinel, dtype=torch.float32, device=dev)
        buffer[:rows, 0] = ops["activation_scale"]
        kept = buffer.clone()
        got = launch(k, dict(ops, activation_scale=buffer), new_out(numerics.GEOM, rows, dev))
        torch.cuda.synchronize()
        assert_same_bytes(got, want, f"rows {rows}: a 32-element scale buffer, {sentinel} past the rows")
        assert torch.equal(buffer.view(torch.int32), kept.view(torch.int32)), "the scale buffer was written"
    column = launch(k, dict(ops, activation_scale=ops["activation_scale"].reshape(rows, 1)), new_out(numerics.GEOM, rows, dev))
    assert_same_bytes(column, want, f"rows {rows}: the [rows, 1] column")


def test_weight_scale_as_a_column_writes_the_bytes_of_the_vector():
    """``weight_scale`` as ``[N, 1]`` (a per-channel scale kept as a column) binds without a copy and writes the bytes of ``[N]``."""
    dev = device_or_skip()
    numerics, rows = C_17K2R, 12
    k = _entry(dev, numerics)
    ops = take_rows(_ops(dev, numerics, "random"), slice(0, rows))
    want = launch(k, ops, new_out(numerics.GEOM, rows, dev)).clone()
    column = ops["weight_scale"].reshape(-1, 1)
    assert column.data_ptr() == ops["weight_scale"].data_ptr()
    got = launch(k, dict(ops, weight_scale=column), new_out(numerics.GEOM, rows, dev))
    torch.cuda.synchronize()
    assert_same_bytes(got, want, "weight_scale [N, 1] against [N]")


def test_graph_capture_replays_bitwise_with_eager():
    dev = device_or_skip()
    cells = ((C_IN4, 6), (C_OUT2, 6), (C_IN2, 24), (C_16K1, 6), (C_5K2, 6), (C_5K4, 12))  # split 4, 2 and 1; one wave and two
    cells += ((C_34K4R, 6), (C_10K2R, 12), (C_14K1R, 6))  # the per-channel-row form at split 4, 2 and 1; five waves, two and one
    layers = [(_entry(dev, numerics), _ops(dev, numerics, "random", seed=7), rows) for numerics, rows in cells]
    eager = [_run(k, ops, rows).clone() for k, ops, rows in layers]  # compile + warm
    outs = [new_out(k.geometry, rows, dev, fill=0.0) for k, _, rows in layers]
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for (k, ops, rows), o in zip(layers, outs):
            _run(k, ops, rows, out=o)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        for (k, ops, rows), o in zip(layers, outs):
            _run(k, ops, rows, out=o)
    for _ in range(3):
        for o in outs:
            o.zero_()
        g.replay()
        torch.cuda.synchronize()
        for e, o in zip(eager, outs):
            assert_same_bytes(o, e, "graph replay against eager")
    # the graph binds the operands' storage: new bytes in the same activation tensor are what the next replay computes
    k, ops, rows = layers[0]
    saved = ops["activation"][:rows].clone()
    try:
        ops["activation"][:rows].copy_(_ops(dev, k.geometry, "wide")["activation"][:rows])
        want = _run(k, ops, rows).clone()
        g.replay()
        torch.cuda.synchronize()
        assert_same_bytes(outs[0], want, "graph replay after the activation's bytes changed")
    finally:
        ops["activation"][:rows].copy_(saved)
    # and the scale vectors' storage: new row scales in the same tensor are what the next replay multiplies by
    index = len(cells) - 3
    k, ops, rows = layers[index]
    assert per_channel_row(k.numerics)
    saved = ops["activation_scale"][:rows].clone()
    try:
        ops["activation_scale"][:rows].mul_(1.25)
        want = _run(k, ops, rows).clone()
        g.replay()
        torch.cuda.synchronize()
        assert_same_bytes(outs[index], want, "graph replay after the row scales' bytes changed")
        assert int((raw(want) != raw(eager[index])).sum()) > want.numel() // 2
    finally:
        ops["activation_scale"][:rows].copy_(saved)


@pytest.mark.parametrize("numerics", (C_OUT2, C_5K2R), ids=cid)
def test_warm_call_is_a_cache_hit_that_reads_nothing_and_allocates_nothing(monkeypatch, numerics):
    """After ``compile(rows)`` a launch is a guaranteed hit: with compilation forbidden, device-to-host reads raising and the allocator
    watched, three warm launches of a compiled row count run and write the cold bytes.  One class of each scale form: the pair's
    binding checks, the overlap check and the two scale views are host arithmetic on metadata too."""
    dev = device_or_skip()
    k = build(dev, numerics)
    ops = _ops(dev, numerics, "random")
    k.compile(5)
    assert len(k.compiled) == 1 and k.cfg_for(5) in k.compiled
    out = new_out(numerics.GEOM, 5, dev)
    want = _run(k, ops, 5).clone()
    torch.cuda.synchronize()
    mod = k._kernel_module

    def forbidden(cfg):
        raise AssertionError(f"compiled on the execute path: {cfg.describe()}")

    monkeypatch.setattr(mod, "compile_kernel", forbidden)
    warm = take_rows(ops, slice(0, 5))
    allocated = torch.cuda.memory_allocated(dev)
    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(3):
            launch(k, warm, out)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(dev) == allocated, "a warm launch allocated device memory"
    assert_same_bytes(out, want, "warm launch")
    with pytest.raises(AssertionError, match="compiled on the execute path"):
        _run(k, ops, 6)  # a row count that was never compiled reaches the compiler: the plan-time site is compile()


def test_compile_without_rows_covers_every_served_row_count(monkeypatch):
    dev = device_or_skip()
    k = entry.Fp8ProjectionDecode(dev, G_OUT)
    k.compile()
    assert len(k.compiled) == 33 and all(k.cfg_for(r) in k.compiled for r in range(1, 33)) and k.grid_cfg in k.compiled
    monkeypatch.setattr(k._kernel_module, "compile_kernel", lambda cfg: (_ for _ in ()).throw(AssertionError("compiled twice")))
    k.compile()
    ops = _grid_ops(dev, C_OUT2, 100)
    for rows in (1, 13, 32, 33, 64, 100):  # no row count of a prompt compiles anything: one rendering serves them all
        _run(k, ops, rows)
    torch.cuda.synchronize()


def test_more_than_the_served_rows_is_a_typed_decline_never_a_provider_switch():
    """The ceiling on the device: 8,192 rows launch, 8,193 are a ``NotImplementedError`` at the launch and at the plan-time compile
    -- never another kernel or provider -- and nothing is written."""
    dev = device_or_skip()
    k = _entry(dev, C_OUT2)
    g = G_OUT
    weight = torch.zeros(g.OUT_FEATURES, g.IN_FEATURES, dtype=torch.uint8, device=dev).view(E4M3)
    activation = torch.zeros(8193, g.IN_FEATURES, dtype=torch.uint8, device=dev).view(E4M3)
    scale = torch.ones(1, dtype=torch.float32, device=dev)
    out = torch.full((8193, g.OUT_FEATURES), 7.0, dtype=torch.bfloat16, device=dev)
    with pytest.raises(NotImplementedError, match="at most 8192 rows per call; got 8193"):
        k(weight, activation, scale, out)
    with pytest.raises(NotImplementedError, match="at most 8192 rows"):
        k.compile(8193)
    torch.cuda.synchronize()
    assert int((out != 7.0).sum()) == 0, "a declined call wrote"
    assert k(weight, activation[:8192], scale, out[:8192]) is not None
    torch.cuda.synchronize()
    assert int((out[:8192] != 0).sum()) == 0 and int((out[8192:] != 7.0).sum()) == 0, "8,192 rows of zeros, and nothing past them"


# ---------------------------------------------------------------------------------------------------------------------------
# device: the token grid (33 .. 8,192 rows in ONE launch)
# ---------------------------------------------------------------------------------------------------------------------------
_GRID_OPS = {}


def _grid_ops(dev, numerics, rows, kind="random", seed=7, integer=False):
    """Operands of ``rows`` rows for a class (a per-tensor class: its geometry's set), built once per key and kept for ONE class at a
    time -- a set of 8,192 rows is hundreds of megabytes on the device."""
    what = numerics if per_channel_row(numerics) else numerics.GEOM
    key = (str(dev), what, rows, kind, seed, integer)
    if key not in _GRID_OPS:
        _GRID_OPS.clear()
        _GRID_OPS[key] = integer_operands(what, rows, dev, seed) if integer else make_operands(what, rows, dev, seed, kind)
    return _GRID_OPS[key]


def _one_tile_calls(k, ops, rows):
    """The rows of a call handed over in calls of at most 32 rows -- ONE token tile each, the form every row count up to 32 is
    validated in: the bytes a token grid has to write."""
    want = new_out(k.geometry, rows, ops["weight"].device)
    for first in range(0, rows, 32):
        last = min(first + 32, rows)
        launch(k, take_rows(ops, slice(first, last)), want[first:last])
    return want


GRID_DEVICE_ROWS = (33, 64, 65, 1000, 8191, 8192)


@pytest.mark.parametrize("numerics", CLASSES, ids=cid)
def test_a_token_grid_writes_the_bytes_of_the_one_tile_calls(numerics):
    """Every served class, 33 .. 8,192 rows in ONE call: a row count one past a tile, tile multiples, a count that is no multiple
    of 32, and the ceiling with the count below it.  The call writes, byte for byte, what the same rows write in calls of at most
    32 rows; it writes nothing past its rows (``out`` is the head of a taller buffer that keeps its sentinel); the operands hold
    their bytes; and ONE rendering served every count."""
    dev = device_or_skip()
    g = numerics.GEOM
    k = _entry(dev, numerics)
    ops = _grid_ops(dev, numerics, 8192, "wide")
    before = {name: raw(t).clone() for name, t in ops.items()}
    tall = torch.empty(8192 + 40, g.OUT_FEATURES, dtype=torch.bfloat16, device=dev)
    want = _one_tile_calls(k, ops, 8192)
    torch.cuda.synchronize()
    compiled = len(k.compiled)
    for rows in GRID_DEVICE_ROWS:
        tall.fill_(7.0)
        got = launch(k, take_rows(ops, slice(0, rows)), tall[:rows])
        torch.cuda.synchronize()
        assert got.data_ptr() == tall.data_ptr() and tuple(got.shape) == (rows, g.OUT_FEATURES)
        assert int((tall[rows:] != 7.0).sum()) == 0, f"{cid(numerics)}: rows past {rows} were written"
        assert_same_bytes(tall[:rows], want[:rows], f"{cid(numerics)}: {rows} rows in one call against calls of at most 32 rows")
    assert k.grid_cfg in k.compiled and len(k.compiled) <= compiled + 1, "one rendering for every row count above a tile"
    for name, t in ops.items():
        assert torch.equal(raw(t), before[name]), f"{name} was modified"


@pytest.mark.parametrize("kind", ("random", "wide"))
@pytest.mark.parametrize("numerics", CLASSES, ids=cid)
def test_a_token_grid_matches_the_fp64_reference_within_the_bound(numerics, kind):
    """8,191 and 8,192 rows of one call against the fp64 reference under the bound of the class's scale form -- the bar of the
    one-tile cells, unchanged.  The CALL is one launch; the reference is evaluated in pieces of 256 rows (its fp64 terms are large)."""
    dev = device_or_skip()
    k = _entry(dev, numerics)
    ops = _grid_ops(dev, numerics, 8192, kind)
    for rows in (8192, 8191):
        out = _run(k, ops, rows)
        torch.cuda.synchronize()
        assert out.shape == (rows, numerics.GEOM.OUT_FEATURES) and out.dtype == torch.bfloat16
        worst = 0.0
        for first in range(0, rows, 256):
            piece = slice(first, min(first + 256, rows))
            ratio, bad = error_over_reference(out[piece], take_rows(ops, piece), numerics.SPLIT_K)
            assert bad == 0, f"rows {piece}: {bad} elements are non-finite where the reference is finite (or the reverse)"
            worst = max(worst, ratio)
        print(f"{cid(numerics)} rows {rows} {kind}: max |out - ref| / bound = {worst:.4f}")
        assert worst <= 1.0, f"{cid(numerics)} rows {rows}: max |out - ref| / bound = {worst:.4f} > 1"


@pytest.mark.parametrize("numerics", CLASSES, ids=cid)
def test_a_row_writes_its_bytes_wherever_it_sits_in_a_token_grid(numerics):
    """Batch invariance across token tiles: the rows of a 100-row call in reversed order (every row in another tile, at another
    column, the short last tile now holding other rows) and a 37-row cut from the middle write the bytes each row writes alone."""
    dev = device_or_skip()
    k = _entry(dev, numerics)
    ops = take_rows(_grid_ops(dev, numerics, 8192, "wide"), slice(0, 100))
    alone = new_out(numerics.GEOM, 100, dev)
    for t in range(100):
        launch(k, take_rows(ops, slice(t, t + 1)), alone[t : t + 1])
    torch.cuda.synchronize()
    assert_same_bytes(_run(k, ops, 100), alone, f"{cid(numerics)}: 100 rows against each row alone")
    perm = torch.arange(99, -1, -1, device=dev)
    assert_same_bytes(_run(k, take_rows(ops, perm), 100), alone[perm], f"{cid(numerics)}: the reversed 100 rows")
    cut = take_rows(ops, slice(41, 78))
    assert_same_bytes(_run(k, cut, 37), alone[41:78], f"{cid(numerics)}: 37 rows from the middle")


@pytest.mark.parametrize("numerics", (C_OUT2, C_5K4, C_16K1, C_14K1R, C_34K4R), ids=cid)
def test_exact_integer_operands_of_a_token_grid_write_the_host_bytes(numerics):
    """Operands whose sums are exact in fp32 in any order: 150 rows in one call (five token tiles, the last of 22 rows) write the
    host's bytes -- per-channel-row with arbitrary scales, each row under its own."""
    dev = device_or_skip()
    ops = _grid_ops(dev, numerics, 150, integer=True)
    want, exact = host_bytes(ops)
    assert float(exact.abs().max()) < 2**24
    out = _run(_entry(dev, numerics), ops, 150)
    torch.cuda.synchronize()
    assert_same_bytes(out, want.to(dev), f"{cid(numerics)}: 150 exact rows")


GRID_ARMS = [
    dict(form=Form(MMA_M=64, STAGES=2)),
    dict(form=Form(MMA_M=64, STAGES=7, TOKEN_TILE=8)),
    dict(form=Form(MMA_M=128, STAGES=4)),
    dict(form=Form(MMA_M=64, STAGES=4, TMEM_COLS=64)),
    dict(form=Form(MMA_M=64, STAGES=4, PREWAIT_WEIGHTS=False), pdl=True),
    dict(pdl=True),
    dict(pdl=True, pdl_release=False),
]
GRID_ARM_IDS = [",".join(f"{k}={v}" for k, v in arm.items()).replace("Form", "") for arm in GRID_ARMS]


@pytest.mark.parametrize("numerics, arm", arm_cells(GRID_ARMS, GRID_ARM_IDS))
def test_performance_arms_of_a_token_grid_write_the_default_bytes(numerics, arm):
    """No performance knob changes a byte of a token grid: ring depths, the wider weight tile where the class takes it, more
    tensor-memory columns, a token-tile floor (the grid runs the 32-row tile whatever it says), the weight loader waiting too, the
    dependent-launch attribute and the release -- at 33 rows (two tiles, the second of one row) and at 300 (ten tiles)."""
    dev = device_or_skip()
    ops = _grid_ops(dev, numerics, 300, "wide")
    default, other = _entry(dev, numerics), _entry(dev, numerics, **class_arm(numerics, arm))
    assert other.grid_cfg.HOLD_TMEM and other.grid_cfg.TOKEN_TILE == 32
    for rows in (33, 300):
        want = _run(default, ops, rows)
        torch.cuda.synchronize()
        got = _run(other, ops, rows)
        torch.cuda.synchronize()
        assert_same_bytes(got, want, f"{cid(numerics)} rows {rows} arm {arm}")


@pytest.mark.parametrize("rows", (70, 300))
def test_activation_scale_longer_than_the_rows_of_a_token_grid_reads_its_first_rows(rows):
    """Per-channel-row, a token grid: an ``[R, 1]`` scale buffer of more rows than the call (a row quantiser's own buffer) binds as
    it is; the kernel reads its first ``rows`` elements and the bytes are those of the exact-length vector."""
    dev = device_or_skip()
    k = _entry(dev, C_5K2R)
    ops = _grid_ops(dev, C_5K2R, 300, "wide")
    want = _run(k, ops, rows)
    torch.cuda.synchronize()
    longer = torch.full((512, 1), float("nan"), dtype=torch.float32, device=dev)
    longer[:rows, 0] = ops["activation_scale"][:rows]
    out = new_out(G_5K, rows, dev)
    k(ops["weight"], ops["activation"][:rows], (ops["weight_scale"], longer), out)
    torch.cuda.synchronize()
    assert_same_bytes(out, want, f"rows {rows}: a longer scale buffer")


GRID_RECORD_CELLS = [(C_OUT2, 33, dict()), (C_5K4, 100, dict(pdl=True)), (C_16K1, 8192, dict()), (C_34K4R, 65, dict()), (C_5K2R, 8191, dict(pdl=True))]


@pytest.mark.parametrize("numerics, rows, arm", GRID_RECORD_CELLS, ids=[f"{cid(c)}-rows{r}{'-pdl' if a else ''}" for c, r, a in GRID_RECORD_CELLS])
def test_launch_facts_of_a_token_grid_equal_the_profilers_record(numerics, rows, arm):
    """On the device: a call of more than 32 rows is ONE kernel launch whose profiler record -- name, grid, block, shared memory --
    equals the entry's launch facts for that row count: ``SPLIT_K`` thread blocks along y per token tile.  The name is the token-grid
    rendering's (``r0`` in its text where the class's symbol carries the rendering), one for every row count above a tile."""
    dev = device_or_skip()
    k = build(dev, numerics, **arm)
    ops = take_rows(_grid_ops(dev, numerics, 8192, "random"), slice(0, rows))
    out = new_out(numerics.GEOM, rows, dev)
    assert k.kernel_symbols_for(rows) == (), "nothing is compiled yet"
    record = assert_facts_equal_the_launch(k, lambda: launch(k, ops, out), rows, what=entry.NAME)
    assert tuple(record.grid) == (numerics.GEOM.OUT_FEATURES // k.grid_cfg.MMA_M, numerics.SPLIT_K * -(-rows // 32), 1), record.grid
    text = k.grid_cfg.SYMBOL_TEXT
    if numerics in kcfg.SHAPE_SYMBOL_CLASSES:
        assert text == "" and "Fp8ProjectionDecodeKernel" in record.name, record.name
    else:
        assert f"s{numerics.SPLIT_K}r0_" in text and record.name[:100].startswith(f"cudnn_kernel_cutlass_frost_fp8_projection_decode_{text}_"), (
            record.name,
            text,
        )
    assert k.kernel_symbols_for(33) == k.kernel_symbols_for(8192) == (record.name,) and k.kernel_symbols_for(32) == ()
    assert k.form_for(rows) == asdict(k.grid_cfg) and len(k.compiled) == 1


# (class, rows, arm).  (8192, 2048) at split 2 is absent: its K slice is as long as its operand ring, so no stage is refilled and the
# stress has nothing to fail on.
GRID_STRESS_CELLS = [(C_IN4, 100, dict()), (C_5K4, 100, dict()), (C_16K1, 70, dict()), (C_34K4R, 40, dict()), (C_16K1, 70, dict(form=Form(MMA_M=64, STAGES=4)))]


def _grid_stress_id(cell):
    numerics, rows, arm = cell
    form = arm.get("form")
    return f"{cid(numerics)}-rows{rows}{'' if form is None else f'-m{form.MMA_M}g{form.STAGES}'}"


@pytest.mark.parametrize("cell", GRID_STRESS_CELLS, ids=_grid_stress_id)
def test_warm_stress_of_a_token_grid(cell):
    """The warm stress with byte references (``warm_stress.py``) on token grids: a one-wave class, a split-4 and a split-1 class run
    as written, a per-channel-row class and a given form of several thread blocks per SM -- every launch takes several waves, so a
    thread block is given tensor-memory columns and shared memory another one of the same launch released.  A cold reference that
    equals the host's bytes (exact-integer operands), then warm launches back to back and launches behind a kernel that overwrites
    every SM's shared memory, every output byte compared after every launch -- behind the positive control of this GPU; where the
    control does not reproduce, the cell is skipped as not validated."""
    from warm_stress import StressCase, assert_warm_stress

    dev = device_or_skip()
    numerics, rows, arm = cell
    k = _entry(dev, numerics, **arm)
    cfg = k.cfg_for(rows)
    assert cfg.TOKEN_GRID and cfg.HOLD_TMEM
    ops = _grid_ops(dev, numerics, rows, integer=True)
    want, exact = host_bytes(ops)
    assert float(exact.abs().max()) < 2**24
    want = want.to(dev).contiguous()
    out = new_out(numerics.GEOM, rows, dev)
    k.compile(rows)
    grid = k.launch_shape_for(rows).grid
    report = assert_warm_stress(
        StressCase(
            f"{entry.NAME}: {cfg.describe()}, {rows} rows, tensor memory released late",
            lambda: launch(k, ops, out),
            {"out": out},
            thread_blocks=grid[0] * grid[1],
            refills_per_launch=cfg.K_TILES_PER_SLICE - cfg.STAGES,
            reference={"out": want},
        ),
        warm=512,
        poisoned=512,
    )
    print(report.text())


def test_warm_entry_rejects_a_bad_binding_before_the_compiled_kernel_is_looked_up():
    """The compile key pins the plan-time facts only, so a warm entry would launch on any tensor: the host declines first."""
    dev = device_or_skip()
    k = _entry(dev, C_OUT2)
    ops = _ops(dev, G_OUT, "random")
    out = _run(k, ops, 3)
    torch.cuda.synchronize()
    act = ops["activation"][:3]
    with pytest.raises(TypeError, match="activation must be"):
        k(ops["weight"], act.view(torch.uint8), ops["scale"], out)
    with pytest.raises(TypeError, match="out must be"):
        k(ops["weight"], act, ops["scale"], out.float())
    with pytest.raises(ValueError, match="out must be exactly"):
        k(ops["weight"], act, ops["scale"], new_out(G_OUT, 4, dev))
    with pytest.raises(ValueError, match="one fp32 element"):
        k(ops["weight"], act, torch.ones(2, device=dev), out)
    with pytest.raises(ValueError, match="the entry's"):
        k(ops["weight"].cpu(), act, ops["scale"], out)
    with pytest.raises(ValueError, match=r"weight must be \[8192, 2048\]"):
        k(_ops(dev, G_IN, "random")["weight"], act, ops["scale"], out)
    with pytest.raises(NotImplementedError, match="contiguous"):
        k(ops["weight"], act, ops["scale"], torch.empty(G_OUT.OUT_FEATURES, 3, dtype=torch.bfloat16, device=dev).t())
    z = torch.ones((1, 1), device=dev, dtype=torch.complex64)  # its ``.conj().imag``: a contiguous fp32 view with the lazy negative bit
    with pytest.raises(NotImplementedError, match=r"without the lazy negative bit \(.*\); scale has is_neg\(\) set"):
        k(ops["weight"], act, z.conj().imag, out)
    with pytest.raises(NotImplementedError, match=r"without the lazy negative bit \(.*\); activation has is_neg\(\) set"):
        k(ops["weight"], torch._neg_view(act), ops["scale"], out)


@pytest.mark.parametrize("numerics", (C_IN4, C_5K2R), ids=cid)
def test_trace_raises_no_deprecation_warning_from_the_kernel_package(numerics):
    """A fresh entry's compile -- a real trace on this device's DSL -- attributes no ``DeprecationWarning`` to a file of the entry's
    package: a deprecated DSL accessor in the kernel body shows here on the releases that warn, ahead of the one that drops it.  One
    class of each scale form (the per-channel-row scale step binds DSL names of its own)."""
    dev = device_or_skip()
    k = build(dev, numerics)  # not one of this module's shared entries: nothing is compiled yet, so compile traces
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        k.compile(1)
        k.compile(17)
    assert len(k.compiled) == 2
    package = str(Path(entry.__file__).parent)
    own = [f"{w.filename}:{w.lineno}: {w.message}" for w in seen if issubclass(w.category, DeprecationWarning) and str(w.filename).startswith(package)]
    assert not own, own


def test_reservation_covers_the_kernel_allocation(capfd):
    """The launch reserves the config's mirror of the kernel's shared-memory allocation.  The DSL compares that reservation with the
    kernel's own total at every launch and prints when it is short; that message must never appear for a served form."""
    dev = device_or_skip()
    capfd.readouterr()
    for numerics in CLASSES:
        k = _entry(dev, numerics)
        ops = _ops(dev, numerics, "random")
        for rows in (1, 4, 5, 8, 9, 16, 17, 32):
            _run(k, ops, rows)
        for arm in (dict(form=Form(MMA_M=128, STAGES=4)), dict(form=Form(MMA_M=64, STAGES=2))):
            if takes(numerics, arm):  # the 128-row tile wherever the class takes it
                _run(_entry(dev, numerics, **class_arm(numerics, arm)), ops, 9)
    torch.cuda.synchronize()
    captured = capfd.readouterr()
    assert "may exceed" not in captured.out + captured.err, (captured.out + captured.err)[-2000:]


# The launch matrix in a child interpreter.  The child prints a stage line before every phase and arms its own traceback dump ahead of the
# parent's deadline; the parent reads the LAST stage line to tell a compile stall (a setup budget) from a dispatched kernel that did not
# return (a hang: audit the barrier table of the kernel module -- the limit below is never raised).
CHILD_COMPILE_BUDGET_S = 420  # a cold DSL import plus the child's trace-compiles (54, 90 or 144)
CHILD_DISPATCH_LIMIT_S = 60  # the child's forms x 16 warm launches each take milliseconds
# One child per group of classes: the one-wave classes at their pick; the classes run as written at their pick AND in the given form
# of the same weight tile and ring depth, which releases the tensor memory early -- so both release orders of every class that can
# take more than one wave, and of the split-1 classes, first run where a kernel that does not return is attributed to its stage.
# The per-channel-row classes at their pick (the late release, the only order of that form), with a scale column longer than the rows.
CHILD_GROUPS = {"one-wave": (0, 3, False), "as-written": (3, 7, True), "per-channel-row": (7, 12, False)}
_CHILD = """
import faulthandler, sys, time
faulthandler.dump_traceback_later({dump_s}, exit=False)
print("STAGE import", flush=True)
{tree}
import torch
from cudnn.gemm.frost.projection_decode import fp8_projection_decode as entry
from cudnn.gemm.frost.projection_decode.kernel import fp8_projection_decode_config as kcfg
print("LOADED entry", entry.__file__, flush=True)
print("LOADED config", kcfg.__file__, flush=True)
dev = torch.device("cuda", torch.cuda.current_device())
print("STAGE compile", flush=True)
cells = []
for numerics in kcfg.SERVED_CLASSES[{first}:{last}]:
    g = numerics.GEOM
    w = torch.zeros(g.OUT_FEATURES, g.IN_FEATURES, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    x = torch.zeros(32, g.IN_FEATURES, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    s = torch.ones(1, dtype=torch.float32, device=dev)
    if numerics.SCALE_FORM == kcfg.SCALE_PER_CHANNEL_ROW:
        s = (torch.ones(g.OUT_FEATURES, dtype=torch.float32, device=dev), torch.ones(32, 1, dtype=torch.float32, device=dev))
    kw = dict(split_k=numerics.SPLIT_K, scale_form=numerics.SCALE_FORM)
    for pdl in (False, True):
        entries = [entry.Fp8ProjectionDecode(dev, g, pdl=pdl, **kw)]
        if {given_form}:
            pick = entries[0].cfg_for(1)
            entries.append(entry.Fp8ProjectionDecode(dev, g, pdl=pdl, form=kcfg.Form(MMA_M=pick.MMA_M, STAGES=pick.STAGES), **kw))
        for k in entries:
            for rows in (1, 2, 4, 5, 8, 9, 16, 17, 32):
                k.compile(rows)
                cells.append((k, w, x[:rows], s, torch.empty(rows, g.OUT_FEATURES, dtype=torch.bfloat16, device=dev)))
torch.cuda.synchronize()
print("STAGE dispatch", len(cells), "forms", flush=True)
t0 = time.monotonic()
for k, w, x, s, o in cells:
    for _ in range(16):  # back to back: under pdl each launch is the next one's predecessor, released after its last weight issue
        k(w, x, s, o)
torch.cuda.synchronize()
print("LOADED kernel", cells[0][0]._kernel_module.__file__, flush=True)
print("STAGE done", round(time.monotonic() - t0, 3), "s", flush=True)
"""


@pytest.mark.parametrize("group", CHILD_GROUPS)
def test_launch_matrix_completes_in_a_child_process(group):
    device_or_skip()
    limit = CHILD_COMPILE_BUDGET_S + CHILD_DISPATCH_LIMIT_S
    first, last, given_form = CHILD_GROUPS[group]
    code = _CHILD.format(dump_s=limit - 15, tree=CHILD_TREE, first=first, last=last, given_form=given_form)
    try:
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
        last = [line for line in out.splitlines() if line.startswith("STAGE")][-1:] or ["no stage line"]
        if last[0].startswith("STAGE dispatch"):
            pytest.fail(f"a dispatched kernel did not return: audit the barrier table of the kernel module (never raise this limit)\n{out}\n{err[-4000:]}")
        pytest.fail(f"the child ran out of its setup budget before any kernel was dispatched (last line: {last[0]})\n{out}\n{err[-4000:]}")
    assert proc.returncode == 0, f"child failed:\n{proc.stdout}\n{proc.stderr[-4000:]}"
    assert "STAGE done" in proc.stdout, proc.stdout
    assert "may exceed" not in proc.stdout + proc.stderr, "the launch reserved less shared memory than the kernel allocates"
    tree = dict(entry=entry.__file__, config=kcfg.__file__, kernel=KERNEL_FILE)
    assert loaded_files(proc.stdout) == tree, f"the child did not dispatch the kernel of the tree under test ({tree}):\n{proc.stdout}"
    print(proc.stdout)


@pytest.mark.parametrize("rows", (1, 32))
@pytest.mark.parametrize("numerics", CLASSES, ids=cid)
def test_warm_launches_keep_writing_the_cold_bytes(numerics, rows):
    """A stale read across a ring refill shows on WARM launches only, so two launches prove nothing: 2,000 back-to-back launches that
    alternate two operand sets into a ring of output buffers, every output compared byte for byte with its cold reference -- per block,
    after the block's launches, so that no compare sits between two launches; once plainly and once behind another kernel."""
    dev = device_or_skip()
    k = _entry(dev, numerics)
    sets = [take_rows(_ops(dev, numerics, kind), slice(0, rows)) for kind in ("wide", "random")]
    cold = []
    for ops in sets:
        torch.cuda.synchronize()
        cold.append(_run(k, ops, rows).clone())
    torch.cuda.synchronize()
    ring = [new_out(numerics.GEOM, rows, dev) for _ in range(16)]
    filler = torch.ones(1 << 20, device=dev)
    wrong = launches = 0
    for behind_another_kernel in (False, True):
        for block in range(1000 // 16 + 1):
            for i, o in enumerate(ring):
                if behind_another_kernel:
                    filler.mul_(1.0)
                launch(k, sets[(block + i) % 2], o)
            torch.cuda.synchronize()
            for i, o in enumerate(ring):
                wrong += int(bool((raw(o) != raw(cold[(block + i) % 2])).any()))
            launches += len(ring)
    assert launches >= 2000
    assert wrong == 0, f"{wrong} of {launches} warm launches wrote other bytes than the cold launch"


LAUNCH_RECORD_CELLS = [(C_IN4, 1, dict()), (C_IN4, 6, dict(pdl=True)), (C_IN2, 9, dict()), (C_OUT2, 1, dict())]
LAUNCH_RECORD_IDS = ["in-split4-rows1", "in-split4-rows6-pdl", "in-split2-rows9", "out-split2-rows1"]
LAUNCH_RECORD_CELLS += [(C_5K4, 9, dict()), (C_5K2, 6, dict(pdl=True)), (C_16K1, 6, dict(pdl=True)), (C_14K1, 1, dict())]
LAUNCH_RECORD_CELLS += [(C_16K1, 6, dict(pdl=True, form=Form(MMA_M=128, STAGES=8)))]
LAUNCH_RECORD_IDS += ["n5120k6144-split4-rows9", "n5120k6144-split2-rows6-pdl", "n16384k5120-split1-rows6-pdl", "n14336k5120-split1-rows1"]
LAUNCH_RECORD_IDS += ["n16384k5120-split1-rows6-pdl-given-form"]
LAUNCH_RECORD_CELLS += [(C_34K4R, 9, dict()), (C_10K2R, 6, dict(pdl=True)), (C_14K1R, 1, dict())]
LAUNCH_RECORD_CELLS += [(C_5K2R, 17, dict(pdl=True, form=Form(MMA_M=64, STAGES=8, HOLD_TMEM=True)))]
LAUNCH_RECORD_IDS += ["n34816k5120-split4-rows9-chanrow", "n5120k10240-split2-rows6-pdl-chanrow", "n14336k5120-split1-rows1-chanrow"]
LAUNCH_RECORD_IDS += ["n5120k6144-split2-rows17-pdl-given-form-chanrow"]


@pytest.mark.parametrize("numerics, rows, arm", LAUNCH_RECORD_CELLS, ids=LAUNCH_RECORD_IDS)
def test_launch_facts_equal_the_profilers_record_of_a_launch(numerics, rows, arm):
    """On the device: one launch of the entry's pick for ``rows`` on THIS part (each served class; one under dependent launch) is ONE
    kernel whose profiler record -- name, grid, block, shared memory -- equals the entry's launch facts; nothing is named before the
    first compile, and another row count of the entry is named only once it is compiled.  A fresh entry per cell (not the module's
    shared ones): the cell reads the compile cache.  The helper synchronises between its warm launch and the recorded one, so the
    dependent-launch form finds no kernel in flight."""
    dev = device_or_skip()
    k = build(dev, numerics, **arm)
    ops = take_rows(_ops(dev, numerics, "random"), slice(0, rows))
    out = new_out(numerics.GEOM, rows, dev)
    assert k.kernel_symbols_for(rows) == (), "nothing is compiled yet"
    record = assert_facts_equal_the_launch(k, lambda: launch(k, ops, out), rows, what=entry.NAME)
    assert record.name.startswith("cudnn_kernel_cutlass_frost_fp8_projection_decode_"), record.name
    text = k.cfg_for(rows).SYMBOL_TEXT
    if numerics in kcfg.SHAPE_SYMBOL_CLASSES:
        assert text == "" and "Fp8ProjectionDecodeKernel" in record.name, record.name
    else:  # the launched kernel's name carries the rendering's text inside its first 100 characters
        assert text and record.name[:100].startswith(f"cudnn_kernel_cutlass_frost_fp8_projection_decode_{text}_"), (record.name, text)
        assert text.endswith("v1") == per_channel_row(numerics), text
    other = 32 if rows != 32 else 1
    assert k.kernel_symbols_for(other) == (), "a row count that was not compiled names nothing"
    assert k.form_for(rows) == asdict(k.cfg_for(rows)) and (k.form_for(rows)["PDL"], k.form_for(rows)["ROWS"]) == (bool(arm.get("pdl")), rows)


def test_renderings_of_a_class_run_as_written_have_a_symbol_each():
    """Compiled, not launched: at one class and row count the pick, the pick under dependent launch, the pick without the release and
    the given form of the pick's tile and depth (the early tensor-memory release) are four renderings with four symbols, each
    carrying its ``SYMBOL_TEXT``; two row counts of one entry differ too.  At a one-wave class the same four share one symbol."""
    dev = device_or_skip()

    def symbols(numerics, rows):
        pick = entry.Fp8ProjectionDecode(dev, numerics.GEOM, split_k=numerics.SPLIT_K).cfg_for(rows)
        arms = (dict(), dict(pdl=True), dict(pdl=True, pdl_release=False), dict(form=Form(MMA_M=pick.MMA_M, STAGES=pick.STAGES)))
        found = []
        for arm in arms:
            k = entry.Fp8ProjectionDecode(dev, numerics.GEOM, split_k=numerics.SPLIT_K, **arm)
            k.compile(rows)
            (symbol,) = k.kernel_symbols_for(rows)
            found.append((symbol, k.cfg_for(rows).SYMBOL_TEXT))
        return found

    for numerics in (C_5K4, C_14K1):
        found = symbols(numerics, 6) + symbols(numerics, 7)[:1]
        assert len({symbol for symbol, _ in found}) == len(found) == 5, found
        assert all(text and symbol[:100].startswith(f"cudnn_kernel_cutlass_frost_fp8_projection_decode_{text}_") for symbol, text in found), found
    shared = symbols(C_OUT2, 6)
    assert len({symbol for symbol, _ in shared}) == 1 and {text for _, text in shared} == {""}, shared


def test_the_two_scale_forms_of_one_geometry_and_split_have_a_symbol_each():
    """Compiled, not launched: ``(14336, 5120)`` split 1 and ``(5120, 6144)`` split 2 are served in both scale forms.  At one row
    count the pick of each form is a rendering of its own with a symbol of its own -- the per-channel-row one carries the per-tensor
    text with the form token behind it, inside the first 100 characters -- with and without dependent launch."""
    dev = device_or_skip()
    for chanrow, tensor in ((C_14K1R, C_14K1), (C_5K2R, C_5K2)):
        found = []
        for numerics in (tensor, chanrow):
            for arm in (dict(), dict(pdl=True)):
                k = build(dev, numerics, **arm)
                k.compile(6)
                (symbol,) = k.kernel_symbols_for(6)
                found.append((symbol, k.cfg_for(6).SYMBOL_TEXT))
        assert len({symbol for symbol, _ in found}) == len(found) == 4, found
        assert all(text and symbol[:100].startswith(f"cudnn_kernel_cutlass_frost_fp8_projection_decode_{text}_") for symbol, text in found), found
        assert [text for _, text in found[2:]] == [text + "v1" for _, text in found[:2]], found


# (class, rows, arm).  The classes run as written, at their pick: the 8- and the 32-row token tile, and nine rows where the grid first
# takes two waves.  Then the cases a pick does not reach: the given form that releases the tensor memory EARLY where the grid takes
# more than one wave (a CTA of the second wave can be given columns a CTA of the first deallocated), and a form of the split-1 classes
# small enough for several thread blocks per SM (their picks sit one per SM, below the geometry the stress's control is run in).
STRESS_CELLS = [(numerics, rows, dict()) for numerics in AS_WRITTEN for rows in (1, 32)] + [(C_5K4, 9, dict()), (C_5K2, 9, dict())]
STRESS_CELLS += [(C_5K4, rows, dict(form=Form(MMA_M=64, STAGES=7))) for rows in (9, 32)]
STRESS_CELLS += [(numerics, 1, dict(form=Form(MMA_M=64, STAGES=4, HOLD_TMEM=hold))) for numerics in (C_16K1, C_14K1) for hold in (True, False)]
# The per-channel-row form, at its pick (the late release, the only order of the form): (34816, 5120) split 4 at one and at eight rows
# -- four to five waves, so a thread block takes over tensor-memory columns another one released -- and (5120, 10240) split 2 at
# nine and at 32 rows, two waves on a part of 148 or 152 SMs.
STRESS_CELLS += [(C_34K4R, rows, dict()) for rows in (1, 8)] + [(C_10K2R, rows, dict()) for rows in (9, 32)]


def _stress_id(cell):
    numerics, rows, arm = cell
    form = arm.get("form")
    tail = "" if form is None else f"-m{form.MMA_M}g{form.STAGES}-{'late' if form.HOLD_TMEM else 'early'}"
    return f"{cid(numerics)}-rows{rows}{tail}"


@pytest.mark.parametrize("cell", STRESS_CELLS, ids=_stress_id)
def test_warm_stress_of_the_classes_run_as_written(cell):
    """The warm stress with byte references (``warm_stress.py``): a cold reference behind a cache flush that equals the host's bytes
    (exact-integer operands), then warm launches back to back and launches each behind a kernel that overwrites every SM's shared
    memory, every output byte compared after every launch -- behind the positive control of this GPU; where the control does not
    reproduce, the cell is skipped as not validated.  The stage counted as refilled is the operand ring (a K slice is longer than the
    ring at every one of these forms).  A per-channel-row cell runs with arbitrary scales per weight row and per activation row;
    its reference is the host's fp32 arithmetic in the kernel's order."""
    from warm_stress import StressCase, assert_warm_stress

    dev = device_or_skip()
    numerics, rows, arm = cell
    k = _entry(dev, numerics, **arm)
    cfg = k.cfg_for(rows)
    ops = take_rows(_ops(dev, numerics, integer=True), slice(0, rows))
    want, exact = host_bytes(ops)
    assert float(exact.abs().max()) < 2**24
    want = want.to(dev).contiguous()
    out = new_out(numerics.GEOM, rows, dev)
    k.compile(rows)
    report = assert_warm_stress(
        StressCase(
            f"{entry.NAME}: {cfg.describe()}, tensor memory released {'late' if cfg.HOLD_TMEM else 'early'}",
            lambda: launch(k, ops, out),
            {"out": out},
            thread_blocks=cfg.CTAS,
            refills_per_launch=cfg.K_TILES_PER_SLICE - cfg.STAGES,
            reference={"out": want},
        ),
        warm=1024,
        poisoned=1024,
    )
    print(report.text())


def test_dependent_launch_reads_the_row_scales_behind_a_predecessor_that_released_early():
    """The per-channel-row form under dependent launch, on a device.  ``activation_scale`` can be a predecessor's OUTPUT, like
    ``activation``.  The stream predecessor here releases its dependents as its FIRST statement and only then writes the rows AND
    their scales -- one buffer, the scales at its end (``pdl_dependent_copy.EarlyReleaseWriter``: one thread block walks the buffer
    in many passes, of which only the last leaves the written values).  The entry's kernel therefore STARTS while both operands hold
    other bytes, and its waits are the only thing that holds its reads.

    The positive control comes first: a dependent WITHOUT a wait copies the buffer's tail (the scales among it) behind the same
    writer and must read other bytes than the written ones, eagerly and replayed from a CUDA graph.  Where the early start does
    not reproduce the cell SKIPS (a coverage gap, not a pass); either outcome is one line of the run's "measured" section.  Then
    the entry, in the wait and the wait + release arm, eager (warm launches) and captured: ``out`` is bitwise that of the plain
    entry on the written values."""
    dev = device_or_skip()
    import frost_routing
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    numerics, rows = C_5K2R, 32
    g = numerics.GEOM
    base = _ops(dev, numerics, "wide")
    lead, row_bytes = 1 << 22, rows * g.IN_FEATURES  # the writer walks `lead` bytes in front of the row data: long against a launch's start
    new_bytes = torch.zeros(lead + row_bytes + 4 * rows, dtype=torch.uint8, device=dev)
    new_bytes[lead : lead + row_bytes] = base["activation"].view(torch.uint8).reshape(-1)
    new_bytes[lead + row_bytes :] = base["activation_scale"].view(torch.uint8)
    buf = torch.zeros_like(new_bytes)
    stale = buf.clone()
    ops = dict(
        weight=base["weight"],
        activation=buf[lead : lead + row_bytes].view(E4M3).view(rows, g.IN_FEATURES),
        weight_scale=base["weight_scale"],
        activation_scale=buf[lead + row_bytes :].view(torch.float32),
    )
    writer, unwaited = EarlyReleaseWriter(dev), DependentCopy(dev, wait=False)
    tail = 4096
    seen = torch.zeros(tail, dtype=torch.uint8, device=dev)

    def control():
        writer(new_bytes, buf)
        unwaited(buf[-tail:], seen)  # no wait: it reads whatever the buffer's tail holds when it starts

    def early_starts(run):
        count = 0
        for _ in range(4):
            buf.copy_(stale)
            seen.zero_()
            torch.cuda.synchronize()  # an idle stream: the writer is the dependent's only predecessor in flight
            run()
            torch.cuda.synchronize()
            assert torch.equal(buf, new_bytes), "the writer leaves the written bytes"
            count += int(not torch.equal(seen, new_bytes[-tail:]))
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
    key = "FP8 projection decode, per-channel-row scale form: the waits behind an early-releasing predecessor"
    seen_text = f"the control (a dependent without a wait) read other bytes than the written ones in {eager} of 4 eager launches and {captured} of 4 replays"
    if eager + captured == 0:
        frost_routing.measured(key, f"NOT COMPARED: {seen_text} -- the early start did not reproduce on this device")
        pytest.skip(f"{seen_text}: the early start did not reproduce on this device (a coverage gap, not a pass)")
    want = _run(_entry(dev, numerics), base, rows).clone()
    torch.cuda.synchronize()
    compared, differing = 0, []
    for arm in (dict(pdl=True, pdl_release=False), dict(pdl=True)):
        k = _entry(dev, numerics, **arm)
        k.compile(rows)
        out = new_out(g, rows, dev)

        def chain():
            writer(new_bytes, buf)  # releases at its entry, then writes the rows and their scales
            launch(k, ops, out)  # may start at once; every read of the rows and of their scales is behind a wait

        def restore():
            buf.copy_(stale)
            out.fill_(float("nan"))
            torch.cuda.synchronize()

        def compare(label):
            nonlocal compared
            torch.cuda.synchronize()
            compared += 1
            try:
                assert_same_bytes(out, want, f"{arm}, {label}")
            except AssertionError as err:
                differing.append(str(err))

        restore()
        chain()  # the kernel's first launch cannot start early: warm-up only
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
    text = f"{compared - len(differing)} of {compared} launches of the entry equal the plain entry; {seen_text}"
    frost_routing.measured(key, ("COMPARED, equal: " if not differing else "FAILED: ") + text)
    assert not differing, f"behind the early-releasing writer {len(differing)} of {compared} launches differ from the plain entry:\n" + "\n".join(differing)
