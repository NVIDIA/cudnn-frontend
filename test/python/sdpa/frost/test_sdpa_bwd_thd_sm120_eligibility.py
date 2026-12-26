# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 packed backward width, GQA and tile-resource declaration boundaries."""

from dataclasses import replace

import pytest

import cudnn
from cudnn.sdpa.bwd import engines
from test_sdpa_bwd_d128_thd_eligibility import compiler_version, facts as d128_facts

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


def facts(**overrides):
    value = d128_facts(**overrides)
    ports = []
    for role in ("q", "k", "v", "o", "dO", "dQ", "dK", "dV"):
        q_side = role in ("q", "o", "dO", "dQ")
        h = value.h_q if q_side else value.h_kv
        n = value.s_q if q_side else value.s_kv
        d = value.d_v if role in ("v", "o", "dO", "dV") else value.d_qk
        ports.append((role, (value.b, h, n, d), (n * h * d, d, h * d, 1)))
    return replace(value, port_layouts=tuple(ports))


def reason(**overrides):
    value = facts(device_cc=(12, 0), **overrides)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_bwd_sm120_f16_two_subgroup")
    return engines.mismatch(spec.capabilities, value)


@pytest.mark.parametrize("packing", ["TH1", "HN"])
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_frost_thd_sm120_admission(packing, dtype):
    assert reason(packing=packing, dtype=dtype) is None


@pytest.mark.parametrize(
    "overrides,token",
    [
        ({"d_qk": 257, "d_v": 128}, "8"),
        ({"d_qk": 127, "d_v": 120}, "8"),
        ({"d_qk": 64, "d_v": 520}, "512"),
        ({"has_dsink": True}, "sink_token"),
        ({"scale": float("inf")}, "finite"),
        ({"scale": float("nan")}, "finite"),
        ({"max_total_seq_len_q": None}, "positive"),
        ({"b": 65536}, "grid"),
        ({"s_kv": 2**31 - 63}, "rounding"),
    ],
)
def test_frost_thd_sm120_declines_outside_scope(overrides, token):
    assert token.lower() in reason(**overrides).lower()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "overrides",
    [
        {"d_qk": 64, "d_v": 128},
        {"d_qk": 8, "d_v": 256},
        {"window_left": 64},
        {"window_left": 64, "right_band_widening": True},
        {"scale": -0.1},
        {"scale": 0.0},
        {"deterministic": True},
    ],
    ids=["d64x128", "d8x256", "left-window", "widened-right-band", "negative-scale", "zero-scale", "deterministic"],
)
def test_frost_thd_sm120_serves_head_pairs_windows_and_scale_signs(overrides):
    assert reason(**overrides) is None


@pytest.mark.parametrize("device_cc", [(12, 0), (12, 1)])
def test_frost_thd_sm120_family_admission(device_cc):
    value = facts(device_cc=device_cc)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_bwd_sm120_f16_two_subgroup")
    assert engines.mismatch(spec.capabilities, value) is None


def test_frost_dense_sm120_eligibility_unchanged():
    dense = facts(device_cc=(12, 0), thd=False, padded=False, d_qk=64, d_v=64, h_kv=1)
    assert engines.mismatch(next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_bwd_sm120_f16_fused").capabilities, dense) is None
    row = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_bwd_sm120")
    assert engines.mismatch(row.capabilities, dense) == "this graph is owned by the explicit implementation engine sdpa_bwd_sm120_f16_fused"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "dims,served",
    [
        ((64, 128), True),
        ((8, 256), True),
        ((128, 192), True),
        ((64, 264), True),
        ((320, 384), True),
        ((256, 512), True),
        ((64, 520), False),
        ((520, 576), False),
    ],
)
def test_frost_dense_sm120_value_head_wider_than_query_head(dims, served):
    dense = facts(device_cc=(12, 0), thd=False, padded=False, d_qk=dims[0], d_v=dims[1], h_kv=1)
    owner = "sdpa_bwd_sm120_f16_fused" if max(dims) <= 256 else "sdpa_bwd_sm120_f16_two_subgroup"
    assert (engines.mismatch(next(s for s in engines.ENGINE_SPECS if s.name == owner).capabilities, dense) is None) == served


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("d", [64, 256])
def test_frost_dense_sm120_serves_zero_scale(d):
    dense = facts(device_cc=(12, 0), thd=False, padded=False, d_qk=d, d_v=d, h_kv=1, scale=0.0)
    assert engines.mismatch(next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_bwd_sm120_f16_fused").capabilities, dense) is None


@pytest.mark.parametrize("tile_m,tile_n,accepted", [(64, 64, True), (32, 32, True), (64, 32, True), (None, None, True), (32, 64, False), (64, 128, False)])
def test_frost_thd_tile_domain_is_exact(tile_m, tile_n, accepted):
    value = facts(device_cc=(12, 0))
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_bwd_sm120_f16_two_subgroup")
    result = engines.mismatch(spec.capabilities, value, engines.SdpaBwdKnobs(tile_m=tile_m, tile_n=tile_n))
    assert (result is None) == accepted


@pytest.mark.parametrize("dims", [(64, 64), (128, 128), (192, 128), (256, 256), (248, 184), (64, 264), (256, 512)])
def test_frost_thd_gqa_wide_admission(dims):
    assert reason(d_qk=dims[0], d_v=dims[1], h_kv=1) is None


@pytest.mark.parametrize("tiles,accepted", [((None, None), True), ((32, 32), True), ((32, 64), False), ((64, 32), False), ((64, 64), False)])
def test_frost_thd_wide_tile_resource_boundary(tiles, accepted):
    value = facts(device_cc=(12, 0), d_qk=256, d_v=256, h_kv=1)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_bwd_sm120_f16_two_subgroup")
    result = engines.mismatch(spec.capabilities, value, engines.SdpaBwdKnobs(tile_m=tiles[0], tile_n=tiles[1]))
    assert (result is None) == accepted


@pytest.mark.parametrize("d,expected", [(128, (64, 64)), (192, (32, 32)), (256, (32, 32))])
def test_frost_thd_listed_tiles_replay_native_geometry(d, expected):
    from cudnn.sdpa.bwd.heuristics import default_knobs

    value = facts(device_cc=(12, 0), d_qk=d, d_v=d)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_bwd_sm120_f16_two_subgroup")
    knobs = default_knobs(spec, value)
    assert (knobs.tile_m, knobs.tile_n) == expected
    assert engines.mismatch(spec.capabilities, value, knobs) is None
    assert knobs.to_public() == {cudnn.knob_type.TILE_M: expected[0], cudnn.knob_type.TILE_N: expected[1]}


@pytest.mark.parametrize("batch", [2, 65535])
def test_frost_thd_sm120_q_envelope_launch_boundary(batch):
    from cudnn.sdpa.bwd.sm120_thd_contract import validate_bounds

    # Independent-origin delta and dQ cast launch over the declared B*SQ,
    # even when empty sequences let the packed physical capacity stay tiny.
    last_safe = (2**31 - 1) // batch
    validate_bounds(batch, 1, 1, last_safe, 1, 128, 128, 1, 1, 128**-0.5)
    assert reason(b=batch, h_q=1, h_kv=1, s_q=last_safe, max_total_seq_len_q=1, max_total_seq_len_kv=1) is None
    with pytest.raises(ValueError, match="Int32"):
        validate_bounds(batch, 1, 1, last_safe + 1, 1, 128, 128, 1, 1, 128**-0.5)
    assert "Int32" in reason(b=batch, h_q=1, h_kv=1, s_q=last_safe + 1, max_total_seq_len_q=1, max_total_seq_len_kv=1)


@pytest.mark.parametrize("thd", [False, True])
@pytest.mark.parametrize("dims", [(264, 8), (504, 248), (512, 512), (576, 512), (64, 384), (384, 512)])
@pytest.mark.parametrize("deterministic", [False, True])
def test_wide_native_row_and_knobs(thd, dims, deterministic):
    from cudnn.sdpa.bwd.heuristics import default_knobs

    value = facts(device_cc=(12, 0), thd=thd, d_qk=dims[0], d_v=dims[1], deterministic=deterministic, window_left=17, h_kv=1)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_bwd_sm120_f16_two_subgroup")
    assert engines.mismatch(spec.capabilities, value) is None
    knobs = default_knobs(spec, value)
    assert knobs.to_public() == {cudnn.knob_type.TILE_M: 16, cudnn.knob_type.TILE_N: 16}
    assert engines.mismatch(spec.capabilities, value, knobs) is None
    reason = engines.mismatch(spec.capabilities, value, engines.SdpaBwdKnobs(tile_m=64, tile_n=64))
    assert "16x16" in reason if thd else "outside this engine's domain [16]" in reason  # dense graphs reach it only above D 256


@pytest.mark.parametrize(
    "overrides,token",
    [
        ({"d_qk": 584}, "envelope"),
        ({"d_qk": 576, "d_v": 576}, "D_V"),
        ({"scale": float("inf")}, "finite"),
        ({"scale": float("nan")}, "finite"),
        ({"has_bias": True}, "bias"),
        ({"has_sink": True}, "sink"),
        ({"max_total_seq_len_q": 2**21}, "Int32"),
    ],
)
def test_wide_bounds_decline(overrides, token):
    args = dict(d_qk=512, d_v=512)
    args.update(overrides)
    assert token.lower() in reason(**args).lower()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("scale", [-0.1, 0.0], ids=["negative-scale", "zero-scale"])
@pytest.mark.parametrize("dims", [(512, 512), (576, 512)])
def test_wide_bounds_serve_scale_signs(scale, dims):
    assert reason(d_qk=dims[0], d_v=dims[1], scale=scale) is None


def test_wide_flavor_does_not_expand_sm80():
    from cudnn.sdpa.bwd.api_dsl import _sm80_bwd_pick_flavor

    with pytest.raises(ValueError, match="no flavor"):
        _sm80_bwd_pick_flavor(512, 512)


@pytest.mark.parametrize("batch", [2, 65535])
def test_frost_thd_sm120_kv_envelope_launch_boundary(batch):
    from cudnn.sdpa.bwd.sm120_thd_contract import validate_bounds

    # Few live tokens do not shrink the origin-aware GQA reduction grid.
    last_safe = (2**31 - 1) // batch
    validate_bounds(batch, 2, 1, 1, last_safe, 64, 64, batch, batch, 64**-0.5)
    assert reason(b=batch, h_q=2, h_kv=1, s_q=1, s_kv=last_safe, d_qk=64, d_v=64, max_total_seq_len_q=batch, max_total_seq_len_kv=batch) is None
    with pytest.raises(ValueError, match="KV envelope"):
        validate_bounds(batch, 2, 1, 1, last_safe + 1, 64, 64, batch, batch, 64**-0.5)
    assert "KV envelope" in reason(b=batch, h_q=2, h_kv=1, s_q=1, s_kv=last_safe + 1, d_qk=64, d_v=64, max_total_seq_len_q=batch, max_total_seq_len_kv=batch)


class _FakeTensor:
    def __init__(self, dim, stride, data_type=cudnn.data_type.FLOAT):
        self._dim, self._stride, self._dtype = tuple(dim), tuple(stride), data_type

    def get_dim(self):
        return self._dim

    def get_stride(self):
        return self._stride

    def get_data_type(self):
        return self._dtype


@pytest.mark.parametrize("with_dsink", [False, True])
def test_frost_thd_sm120_accepts_sink_and_valid_dsink(with_dsink):
    sink_t = _FakeTensor((1, 4, 1, 1), (4, 1, 1, 1))
    dsink_t = _FakeTensor((1, 4, 1, 1), (4, 1, 1, 1)) if with_dsink else None
    assert reason(h_q=4, h_kv=2, has_sink=True, sink_t=sink_t, has_dsink=with_dsink, dsink_t=dsink_t) is None


@pytest.mark.parametrize(
    "dsink_t,token",
    [
        (_FakeTensor((1, 4, 1, 1), (4, 1, 1, 1), cudnn.data_type.HALF), "float32"),
        (_FakeTensor((1, 2, 1, 1), (2, 1, 1, 1)), "(1, H_q, 1, 1)"),
        (_FakeTensor((1, 4, 1, 1), (4, 0, 1, 1)), "positive head stride"),
    ],
    ids=["bad-dtype", "bad-shape", "zero-stride"],
)
def test_frost_thd_sm120_rejects_invalid_dsink_port(dsink_t, token):
    sink_t = _FakeTensor((1, 4, 1, 1), (4, 1, 1, 1))
    msg = reason(h_q=4, h_kv=2, has_sink=True, sink_t=sink_t, has_dsink=True, dsink_t=dsink_t)
    assert msg is not None and token in msg


@pytest.mark.parametrize("batch", [2, 65535])
def test_wide_kv_envelope_boundary(batch):
    from cudnn.sdpa.bwd.sm120_wide_contract import validate_bounds

    last_safe = (2**31 - 1) // batch
    validate_bounds(batch, 2, 1, 1, last_safe, 512, 512, 1, 1, 512**-0.5, True)
    with pytest.raises(ValueError, match="Int32"):
        validate_bounds(batch, 2, 1, 1, last_safe + 1, 512, 512, 1, 1, 512**-0.5, True)


def test_wide_deterministic_relay_index_boundary():
    from cudnn.sdpa.bwd.sm120_wide_contract import validate_bounds

    # Tiny packed capacities can coexist with a much larger sequence envelope.
    validate_bounds(65535, 32768, 1, 1, 1, 512, 512, 1, 1, 512**-0.5, True, False)
    with pytest.raises(ValueError, match="relay"):
        validate_bounds(65535, 32768, 1, 1, 1, 512, 512, 1, 1, 512**-0.5, True, True)


@pytest.mark.cpu_only_test
def test_frost_thd_sm120_deterministic_relay_index_boundary():
    from cudnn.sdpa.bwd.sm120_thd_contract import validate_bounds

    # 65536 (sequence, head) pairs with one counter per 32-row Q tile of the declared envelope.
    shape = dict(b=2, h_q=32768, h_kv=1, d_qk=256, d_v=256, max_total_seq_len_q=1, max_total_seq_len_kv=1)
    last_safe = 32 * ((2**31 - 1) // 65536)
    validate_bounds(2, 32768, 1, last_safe, 1, 256, 256, 1, 1, 256**-0.5, True)
    validate_bounds(2, 32768, 1, last_safe + 1, 1, 256, 256, 1, 1, 256**-0.5)
    assert reason(s_q=last_safe, deterministic=True, **shape) is None
    assert reason(s_q=last_safe + 1, **shape) is None
    with pytest.raises(ValueError, match="relay"):
        validate_bounds(2, 32768, 1, last_safe + 1, 1, 256, 256, 1, 1, 256**-0.5, True)
    assert "relay" in reason(s_q=last_safe + 1, deterministic=True, **shape)
