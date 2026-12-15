# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ConvKnobs and ConvVariantConfig."""

from __future__ import annotations

import itertools
import subprocess
import sys

import pytest

import cudnn
from cudnn.conv.frost import (
    DEFAULT_CONFIG,
    ConvKnobs,
    ConvTileConfig,
    ConvVariantConfig,
)
from utils import requires_dense_cutedsl


@pytest.mark.L0
def test_conv_variant_metadata_imports_without_cutlass_or_torch() -> None:
    script = """
import sys
from importlib.abc import MetaPathFinder

class BlockOptional(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in ("cutlass", "torch"):
            raise ImportError(f"blocked optional dependency: {fullname}")
        return None

sys.meta_path.insert(0, BlockOptional())
import cudnn
from cudnn.conv.frost import ConvTileConfig, ConvKnobs, ConvVariantConfig

cfg = ConvVariantConfig(tile=ConvTileConfig(128, 128, 128, 2), ab_dtype="bf16", epilogue="relu")
assert cfg.symbol == "frost_bf16_128x128x128_2cta_relu"
assert cfg.stages == 8
assert cfg.shared_memory_bytes == 230400
assert cfg.knobs.to_public_knobs()[cudnn.knob_type.TILE_M] == 128
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


@pytest.mark.L0
def test_conv_knobs_public_round_trip_and_validation() -> None:
    kt = cudnn.knob_type
    tile = ConvTileConfig(64, 256, 128, 2)
    knobs = ConvKnobs(tile=tile, stages=8, split_k_slices=4, swizzle_size=2)
    public = knobs.to_public_knobs()
    assert public == {
        kt.TILE_M: 64,
        kt.TILE_N: 256,
        kt.TILEK: 128,
        kt.CTA_GROUP: 2,
        kt.TILE_CGA_M: 2,
        kt.TILE_CGA_N: 1,
        kt.STAGES: 8,
        kt.SPLIT_K_SLC: 4,
        kt.SWIZZLE: 2,
    }
    assert ConvKnobs.from_public_knobs(public) == knobs

    # Integer keys are also accepted (persisted autotune records).
    int_keyed = {int(k): v for k, v in public.items()}
    assert ConvKnobs.from_public_knobs(int_keyed) == knobs

    # Default stages=None omits STAGES from public knobs.
    auto_knobs = ConvKnobs(tile=ConvTileConfig(128, 128, 128, 1))
    assert kt.STAGES not in auto_knobs.to_public_knobs()
    assert ConvKnobs.from_public_knobs(auto_knobs.to_public_knobs()) == auto_knobs

    # Reject bools, unknown knobs, inconsistent CGA, and out-of-domain values.
    with pytest.raises(ValueError, match="int"):
        ConvKnobs.from_public_knobs({kt.CTA_GROUP: True})
    with pytest.raises(ValueError, match="FROST convolution knob"):
        ConvKnobs.from_public_knobs({kt.SWAP_AB: 1})
    with pytest.raises(ValueError, match="TILE_CGA_M"):
        ConvKnobs.from_public_knobs({kt.CTA_GROUP: 1, kt.TILE_CGA_M: 2})
    with pytest.raises(ValueError, match="TILE_CGA_N"):
        ConvKnobs.from_public_knobs({kt.CTA_GROUP: 1, kt.TILE_CGA_N: 2})
    with pytest.raises(ValueError, match="outside the supported domain"):
        ConvKnobs.from_public_knobs({kt.STAGES: 99}, domains={kt.STAGES: range(2, 7)})


@pytest.mark.L0
def test_conv_variant_config_normalization_and_knobs() -> None:
    kt = cudnn.knob_type
    tile = ConvTileConfig(128, 128, 128, 1)
    by_short = ConvVariantConfig(tile=tile, ab_dtype="bf16", epilogue="identity")
    by_canonical = ConvVariantConfig(tile=tile, ab_dtype="bfloat16", c_dtype="bfloat16", epilogue="identity")
    by_enum = ConvVariantConfig(tile=tile, ab_dtype=cudnn.data_type.BFLOAT16, epilogue="identity")

    assert by_short == by_canonical == by_enum
    assert by_short.symbol == "frost_bf16_128x128x128_1cta_identity"
    assert by_short.k == 64
    assert by_short.cga_shape == (1, 1, 1)
    assert by_short.mma_inst_shape_mnk == (128, 128, 16)
    assert by_short.knobs == ConvKnobs(tile=tile)
    assert by_short.knobs.to_public_knobs()[kt.TILEK] == 128

    knobs = ConvKnobs(tile=ConvTileConfig(64, 128, 128, 2))
    from_k = ConvVariantConfig.from_knobs(knobs, ab_dtype="fp16", epilogue="elu")
    assert from_k.tile == knobs.tile
    assert from_k.knobs == knobs
    assert from_k.symbol == "frost_fp16_64x128x128_2cta_elu"
    assert from_k.stages == 13
    assert from_k.shared_memory_bytes == 230400

    with pytest.raises(ValueError, match="Unsupported dtype"):
        ConvVariantConfig(tile=tile, ab_dtype="int4")
    with pytest.raises(ValueError, match="Unsupported epilogue"):
        ConvVariantConfig(tile=tile, ab_dtype="bf16", epilogue="not_an_epilogue")
    with pytest.raises(ValueError, match="does not match tile"):
        ConvVariantConfig(tile=tile, knobs=ConvKnobs(tile=DEFAULT_CONFIG))


@pytest.mark.L0
def test_conv_variant_config_channel_tail_axis() -> None:
    """A channel-tail variant keeps the mainloop tile, promises only 16-byte rows, and has its own symbol."""
    tile = ConvTileConfig(128, 128, 128, 2)
    full = ConvVariantConfig(tile=tile, ab_dtype="bf16")
    tail = ConvVariantConfig(tile=tile, ab_dtype="bf16", channel_tail=True)

    assert not full.channel_tail
    assert full.channel_divisibility == full.k == tail.k == 64
    assert tail.channel_divisibility == 8
    assert tail != full
    assert full.symbol == "frost_bf16_128x128x128_2cta_identity"
    assert tail.symbol == "frost_conv_fprop_bf16_128x128x128_2cta_identity_ctail"
    assert tail.pipeline_and_smem() == full.pipeline_and_smem()
    assert ConvVariantConfig(tile=tile, ab_dtype="fp16", channel_tail=True).channel_divisibility == 8
    assert ConvVariantConfig(tile=tile, ab_dtype="fp32", channel_tail=True).channel_divisibility == 4
    assert ConvVariantConfig(tile=tile, ab_dtype="fp8_e4m3", c_dtype="bf16", channel_tail=True).channel_divisibility == 16

    for unsupported in (dict(op="conv_wgrad"), dict(ab_dtype="fp4")):
        with pytest.raises(ValueError, match="channel_tail applies to dense conv_fprop only"):
            ConvVariantConfig(tile=tile, channel_tail=True, **unsupported)


@pytest.mark.L0
def test_conv_variant_config_fp16_accumulator_symbol() -> None:
    """An FP16-accumulate variant names its accumulator, so it never shares a symbol with its FP32 twin."""
    tile = ConvTileConfig(128, 128, 128, 1)
    for channel_tail in (False, True):
        acc32 = ConvVariantConfig(tile=tile, ab_dtype="fp16", epilogue="relu", channel_tail=channel_tail)
        acc16 = ConvVariantConfig(tile=tile, ab_dtype="fp16", acc_dtype="fp16", epilogue="relu", channel_tail=channel_tail)
        assert acc16.acc_dtype == "float16"
        assert acc16.symbol != acc32.symbol
    assert ConvVariantConfig(tile=tile, ab_dtype="fp16", acc_dtype="fp16").symbol == "frost_conv_fprop_fp16_128x128x128_1cta_identity_accfp16"
    assert (
        ConvVariantConfig(tile=tile, ab_dtype="fp16", acc_dtype="fp16", channel_tail=True).symbol
        == "frost_conv_fprop_fp16_128x128x128_1cta_identity_accfp16_ctail"
    )


@pytest.mark.L0
def test_conv_variant_config_int8_symbol_and_mma_shape() -> None:
    """INT8 accumulates in INT32: the symbol names it, and one MMA covers 32 INT8 channels (32 bytes of K)."""
    tile = ConvTileConfig(64, 64, 128, 1)
    cfg = ConvVariantConfig(tile=tile, ab_dtype="s8", acc_dtype="s32", epilogue="relu")
    assert (cfg.ab_dtype, cfg.c_dtype, cfg.acc_dtype) == ("int8", "int8", "int32")
    assert (cfg.mlir_ab_dtype, cfg.mlir_acc_dtype) == ("i8", "i32")
    assert cfg.k == 128
    assert cfg.mma_inst_shape_mnk == (64, 64, 32)
    assert cfg.symbol == "frost_conv_fprop_s8_64x64x128_1cta_relu_accs32"
    tail = ConvVariantConfig(tile=tile, ab_dtype="int8", acc_dtype="int32", epilogue="relu", channel_tail=True)
    assert tail.channel_divisibility == 16
    assert tail.symbol == "frost_conv_fprop_s8_64x64x128_1cta_relu_accs32_ctail"


@pytest.mark.L0
def test_fprop_engine_knobs_round_trip_and_plan_routing(monkeypatch) -> None:
    from types import SimpleNamespace
    from cudnn.conv.frost.fprop_engine import FrostConvFpropEngine

    kt = cudnn.knob_type
    engine = FrostConvFpropEngine()
    assert engine.knobs_to_public(None) == {}
    assert engine.knobs_from_public({}) is None

    req = {kt.TILE_M: 64, kt.TILE_N: 128, kt.TILEK: 128, kt.CTA_GROUP: 2}
    native = engine.knobs_from_public(req)
    assert isinstance(native, ConvKnobs)
    assert native.tile == ConvTileConfig(64, 128, 128, 2)
    pub = engine.knobs_to_public(native)
    assert pub[kt.TILE_M] == 64 and pub[kt.TILE_N] == 128 and pub[kt.CTA_GROUP] == 2 and pub[kt.TILE_CGA_M] == 2

    with pytest.raises(ValueError, match="not supported"):
        engine.knobs_from_public({kt.SPLIT_K_SLC: 2})

    # Verify build_plan forwards explicit knobs.tile into sm100_conv_fprop.compile.
    seen = {}
    import cudnn.conv.frost.fprop_engine as fe
    import cudnn.conv.frost.templates.sm100_conv_fprop as fprop_tmpl

    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    x = g.tensor(name="X", dim=[1, 64, 1, 8, 8], stride=[4096, 1, 4096, 512, 64])
    w = g.tensor(name="W", dim=[64, 64, 1, 1, 1], stride=[64, 1, 64, 64, 64])
    y = g.conv_fprop(image=x, weight=w, padding=[0, 0, 0], stride=[1, 1, 1], dilation=[1, 1, 1])
    y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    g.validate()

    monkeypatch.setattr(fe, "_check_cutedsl", lambda *args, **kwargs: None)
    monkeypatch.setattr(fe, "current_device", lambda: 0)

    def fake_compile(**kwargs):
        seen.update(kwargs)
        return lambda *a, **kw: None

    monkeypatch.setattr(fprop_tmpl, "compile", fake_compile)
    engine.build_plan(g, SimpleNamespace(knobs=native))
    assert seen["tile_config"] == ConvTileConfig(64, 128, 128, 2)


@pytest.mark.L0
@requires_dense_cutedsl
def test_variant_config_stages_and_smem_match_fprop_template() -> None:
    import cutlass
    from cudnn.conv.frost.templates import sm100_conv_fprop as conv
    from cudnn.conv.frost.templates.sm100_common import _select_epi_datapath

    smem_cap = cutlass.memory.get_smem_capacity_in_bytes("sm_100")
    for dtype_name, cutlass_dtype, acc_name, acc_dtype in (
        ("bf16", cutlass.BFloat16, "fp32", cutlass.Float32),
        ("fp16", cutlass.Float16, "fp32", cutlass.Float32),
        ("s8", cutlass.Int8, "s32", cutlass.Int32),
    ):
        for m, n, group in itertools.product((64, 128), (64, 128, 256), (1, 2)):
            tile = ConvTileConfig(m, n, 128, group)
            cfg = ConvVariantConfig(tile=tile, ab_dtype=dtype_name, acc_dtype=acc_name, epilogue="identity")
            setup = conv._PersistentConvSetup(acc_dtype, tile)
            exp_acc, exp_ab, exp_c = setup._stage_counts(cutlass_dtype, cutlass_dtype, smem_cap)
            epi = _select_epi_datapath(m, tile.use_2cta_instrs, cutlass_dtype)
            k_tile = tile.cta_tile_k(cutlass_dtype.width)
            elem_bytes = cutlass_dtype.width // 8
            exp_smem = 1024 + (m * k_tile * elem_bytes + (n // group) * k_tile * elem_bytes) * exp_ab + epi.c_tile_rows * epi.subtile_n * elem_bytes * exp_c
            assert cfg.pipeline_and_smem() == (exp_acc, exp_ab, exp_c, exp_smem)
