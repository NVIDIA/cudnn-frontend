# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM80 forward rows on cc 8.6 / 8.9 (the shared-memory budget picks the tiles), the SM89 backward rows on the same two
parts, and Thor (cc 11.0) on the SM100-line rows."""

import pytest

import cudnn
from cudnn.frost import buffers
from cudnn.sdpa import graph_analyzer as ga
from cudnn.sdpa import native_sm80
from cudnn.sdpa.bwd import config_sm80 as bwd_config
from cudnn.sdpa.bwd import engines as bwd_engines
from cudnn.sdpa.fwd import config_sm80 as fwd_config
from cudnn.sdpa.fwd import engines as fwd_engines

pytestmark = [pytest.mark.L0]

A100, GA10X = native_sm80.SMEM_OPTIN_BYTES[(8, 0)], native_sm80.SMEM_OPTIN_BYTES[(8, 9)]


@pytest.fixture(autouse=True)
def _dsl_compiler_is_not_read(monkeypatch):
    """These tests read the architecture tables: the compiler the installed DSL is bound to does not decide them."""
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: None)


def _fwd_facts(**over):
    base = dict(b=2, h_q=4, h_kv=4, s_q=512, s_kv=512, d_qk=128, d_v=128, dtype=cudnn.data_type.BFLOAT16, dtype_o=cudnn.data_type.BFLOAT16, device_cc=(8, 9))
    base.update(over)
    return ga.SdpaGraphFacts(**base)


def _bwd_facts(**over):
    return _fwd_facts(is_backward=True, **over)


def _row(specs, name):
    return next(s for s in specs if s.name == name).capabilities


def _family(specs, lo):
    """The half-precision rows of one arch line: the policy row and the explicit implementations it delegates to."""
    return [
        s.capabilities
        for s in specs
        if s.capabilities.sm_lo == lo and not (s.capabilities.is_fp8 or s.capabilities.is_mxfp8) and s.name != "sdpa_fwd_prefill_sm80_later_parts"
    ]


def _served(rows, mismatch, facts):
    """Some row of the family admits the graph (a policy row may delegate it to one of its explicit implementations)."""
    return any(mismatch(c, facts) is None for c in rows)


@pytest.mark.cpu_only_test
def test_part_table():
    assert native_sm80.part_mismatch((8, 0), "x") is None and native_sm80.part_mismatch((8, 6), "x") is None and native_sm80.part_mismatch((8, 9), "x") is None
    assert "found SM87" in native_sm80.part_mismatch((8, 7), "x") and "found SM90" in native_sm80.part_mismatch((9, 0), "x")
    assert native_sm80.part_mismatch((8, 0), "x", native_sm80.SM80_BACKWARD_PARTS) is None
    assert "requires SM80; found SM86" in native_sm80.part_mismatch((8, 6), "x", native_sm80.SM80_BACKWARD_PARTS)
    assert all(native_sm80.part_mismatch(cc, "x", native_sm80.SM89_BACKWARD_PARTS) is None for cc in ((8, 6), (8, 9)))
    assert "requires SM86 or SM89; found SM80" in native_sm80.part_mismatch((8, 0), "x", native_sm80.SM89_BACKWARD_PARTS)
    assert native_sm80.smem_budget_bytes((8, 0)) == A100 and native_sm80.smem_budget_bytes((8, 6)) == GA10X and native_sm80.smem_budget_bytes((9, 0)) is None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "dims,tile,fits_ga10x",
    [
        ((64, 64), (128, 64), True),
        ((128, 128), (128, 64), True),
        ((192, 128), (128, 64), True),
        ((256, 256), (128, 64), False),
        ((256, 256), (128, 32), True),
        ((256, 256), (64, 64), False),
        ((256, 256), (64, 32), True),
        ((512, 512), (32, 16), True),
        ((576, 512), (32, 16), True),
    ],
)
def test_prefill_smem_model(dims, tile, fits_ga10x):
    used = fwd_config.prefill_smem_bytes(*dims, *tile)
    assert used <= A100 and (used <= GA10X) == fits_ga10x, used


@pytest.mark.cpu_only_test
def test_backward_levers():
    assert bwd_config.d64_smem_bytes() <= GA10X
    params = bwd_config.bwd_params_for_flavor("llama", d_qk=128, d_v=128)
    assert bwd_config.resolved_levers(params) == (2, True)
    assert bwd_config.resolved_levers(bwd_config.bwd_params_for_flavor("llama", d_qk=128, d_v=128, qo_stages=1, dq_smem_coalesce=False)) == (1, False)


@pytest.mark.cpu_only_test
def test_sm80_rows_admit_the_named_parts_only():
    fwd, bwd = _family(fwd_engines.ENGINE_SPECS, 80), _family(bwd_engines.ENGINE_SPECS, 80)
    assert fwd and bwd and all(c.sm_extra == frozenset({86, 89}) for c in fwd) and all(c.sm_extra == frozenset() for c in bwd)
    for cc in ((8, 0), (8, 6), (8, 9)):
        assert _served(fwd, fwd_engines.mismatch, _fwd_facts(device_cc=cc)), cc
    assert _served(bwd, bwd_engines.mismatch, _bwd_facts(device_cc=(8, 0)))
    assert "SM80-80 or SM86 or SM89" in fwd_engines.mismatch(_row(fwd_engines.ENGINE_SPECS, "sdpa_fwd_prefill_sm80"), _fwd_facts(device_cc=(8, 7)))
    assert all("SM8" in fwd_engines.mismatch(c, _fwd_facts(device_cc=(8, 7))) for c in fwd)
    for cc in ((8, 6), (8, 9), (9, 0)):
        assert all(bwd_engines.mismatch(c, _bwd_facts(device_cc=cc)).startswith("requires SM80-80;") for c in bwd), cc
    ada = [_row(bwd_engines.ENGINE_SPECS, n) for n in ("sdpa_bwd_sm89", "sdpa_bwd_sm89_f16_d64")]
    assert all(c.sm_extra == frozenset({86}) for c in ada)
    for cc in ((8, 6), (8, 9)):
        assert _served(ada, bwd_engines.mismatch, _bwd_facts(device_cc=cc)), cc
    for cc in ((8, 0), (8, 7), (9, 0)):
        assert all(bwd_engines.mismatch(c, _bwd_facts(device_cc=cc)).startswith("requires SM89-89 or SM86;") for c in ada), cc


@pytest.mark.cpu_only_test
def test_sm80_forward_bodies_admit_the_named_later_parts_only():
    """The later-parts row runs the SM80 forward bodies on cc 9.0, 10.0, 10.3, 10.7, 12.0 and 12.1, and nowhere else."""
    row = _row(fwd_engines.ENGINE_SPECS, "sdpa_fwd_prefill_sm80_later_parts")
    assert row.sm_lo == 80 and row.sm_extra == frozenset({90, 100, 103, 107, 120, 121})
    for cc in native_sm80.SM80_FORWARD_LATER_PARTS:
        assert fwd_engines.mismatch(row, _fwd_facts(device_cc=cc)) is None, cc
    assert "requires cc 9.0" in fwd_engines.mismatch(row, _fwd_facts(device_cc=(8, 0)))
    for cc in ((8, 6), (8, 9), (10, 6), (11, 0), (12, 2)):
        assert fwd_engines.mismatch(row, _fwd_facts(device_cc=cc)) is not None, cc


@pytest.mark.cpu_only_test
def test_backward_rows_serve_every_envelope_on_their_parts():
    """cc 8.0 on the SM80 rows; cc 8.6 and cc 8.9 on the SM89 rows, the wide pairs included."""
    bwd = _family(bwd_engines.ENGINE_SPECS, 80)
    ada = [_row(bwd_engines.ENGINE_SPECS, n) for n in ("sdpa_bwd_sm89", "sdpa_bwd_sm89_f16_d64")]
    for rows, parts in ((bwd, ((8, 0),)), (ada, ((8, 6), (8, 9)))):
        for cc in parts:
            for d_qk, d_v in ((64, 64), (128, 128), (192, 128), (256, 256), (512, 512), (576, 512)):
                assert _served(rows, bwd_engines.mismatch, _bwd_facts(device_cc=cc, d_qk=d_qk, d_v=d_v)), (cc, d_qk, d_v)


@pytest.mark.cpu_only_test
def test_thor_rides_the_sm100_rows():
    thor = (11, 0)
    assert thor in fwd_engines._THD_ORIGIN_CCS
    from cudnn.sdpa.fwd.config_sm100 import supports_scalar_kv_tail_split
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs

    assert supports_scalar_kv_tail_split((128, 128), device_cc=thor, fp8=False, pertensor=False)
    tail = _fwd_facts(device_cc=thor, h_kv=2, s_q=64, s_kv=257)
    knobs = SdpaFwdKnobs(split_kv=4, tile_m=128, tile_n=128, cga=2, pack_gqa=False)
    assert fwd_engines.mismatch(_row(fwd_engines.ENGINE_SPECS, "sdpa_fwd_prefill_sm100"), tail, knobs) is None
    assert _served(_family(fwd_engines.ENGINE_SPECS, 100), fwd_engines.mismatch, _fwd_facts(device_cc=thor))
    rubin_fwd = _family(fwd_engines.ENGINE_SPECS, 107) + [
        _row(fwd_engines.ENGINE_SPECS, n) for n in ("sdpa_fwd_prefill_sm107_mxfp8", "sdpa_fwd_prefill_sm107_fp8")
    ]
    assert all("SM107" in fwd_engines.mismatch(c, _fwd_facts(device_cc=thor)) for c in rubin_fwd)
    assert fwd_engines.mismatch(_row(fwd_engines.ENGINE_SPECS, "sdpa_fwd_prefill_sm100"), _fwd_facts(device_cc=(11, 5))).startswith(
        "requires SM100-106 or SM110"
    )
    sm100_bwd = _family(bwd_engines.ENGINE_SPECS, 100)
    for over in (dict(d_qk=512, d_v=512), {}, dict(d_qk=192, d_v=128), dict(d_qk=256, d_v=256)):
        assert _served(sm100_bwd, bwd_engines.mismatch, _bwd_facts(device_cc=thor, **over)), over
    assert all("SM107" in bwd_engines.mismatch(c, _bwd_facts(device_cc=thor, d_qk=256, d_v=256)) for c in _family(bwd_engines.ENGINE_SPECS, 107))
    for name in ("sdpa_bwd_sm100_d128_pair", "sdpa_bwd_sm100_d128_accumulation_2cta"):
        assert "requires SM" in bwd_engines.mismatch(_row(bwd_engines.ENGINE_SPECS, name), _bwd_facts(device_cc=thor)), name


@pytest.mark.cpu_only_test
def test_dsl_target_requirement_names_the_part(monkeypatch):
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(buffers, "_cutedsl_has_sm110", lambda: False)
    assert buffers.cutedsl_arch_requirement_error((10, 0)) is None and buffers.cutedsl_arch_requirement_error((10, 7)) is None
    assert "SM110 requires a CuTe DSL build supporting sm_110a" in buffers.cutedsl_arch_requirement_error((11, 0))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm110", lambda: True)
    assert buffers.cutedsl_arch_requirement_error((11, 0)) is None
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: False)
    assert "SM107 requires a CuTe DSL build supporting sm_107a" in buffers.cutedsl_arch_requirement_error((10, 7))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("compiler,declined", [((13, 3), True), ((13, 4), False), ((14, 0), False), (None, False)])
def test_cc_10_7_plans_need_a_dsl_compiler_with_the_target(monkeypatch, compiler, declined):
    """A cc 10.7 plan declines, by version, a DSL bound to a compiler below its floor; the public probe agrees."""
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: compiler)
    fwd_row = _row(fwd_engines.ENGINE_SPECS, "sdpa_fwd_prefill_sm80_later_parts")
    bwd_row = _row(bwd_engines.ENGINE_SPECS, "sdpa_bwd_sm100_f16_two_subgroup")
    for reason in (fwd_engines.mismatch(fwd_row, _fwd_facts(device_cc=(10, 7))), bwd_engines.mismatch(bwd_row, _bwd_facts(device_cc=(10, 7)))):
        assert (reason is not None and "CUDA 13.4" in reason and f"CUDA {compiler[0]}.{compiler[1]}" in reason) if declined else reason is None, reason
    assert cudnn.frost.cutedsl_runtime_available((10, 7)) is not declined
    # The floor belongs to cc 10.7: another part and the device-blind probe do not read the compiler.
    assert fwd_engines.mismatch(fwd_row, _fwd_facts(device_cc=(10, 0))) is None
    assert cudnn.frost.cutedsl_runtime_available((10, 0)) is True and cudnn.frost.cutedsl_runtime_available() is True


@pytest.mark.cpu_only_test
def test_sm80_policy_row_delegates_on_every_admitted_part():
    policy = _row(fwd_engines.ENGINE_SPECS, "sdpa_fwd_prefill_sm80")
    for cc in native_sm80.SM80_ROW_PARTS:
        for d_qk, d_v in ((64, 64), (128, 128), (192, 128), (256, 256), (512, 512), (576, 512)):
            reason = fwd_engines.mismatch(policy, _fwd_facts(device_cc=cc, d_qk=d_qk, d_v=d_v))
            assert reason is not None and "owned by the explicit implementation" in reason, (cc, d_qk, d_v, reason)


def _thd_api(case_kwargs, api_type):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    from d128_thd_test_utils import make_api, make_case

    return make_api(make_case((65, 0, 3), (17, 129, 0), **case_kwargs), api_type=api_type)


@pytest.mark.parametrize(
    "module,name,case_kwargs",
    [
        ("cudnn.sdpa.bwd.api_dsl_sm120_thd", "SdpaBwdDslSm120Thd", {}),
        ("cudnn.sdpa.bwd.api_dsl_sm120_wide", "SdpaBwdDslSm120Wide", dict(heads=6, kv_heads=2, d_qk=512, d_v=512, causal=True, bottom_right=True)),
    ],
)
def test_sm120_backward_check_support_records_the_part(monkeypatch, module, name, case_kwargs):
    import importlib

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (12, 0))
    api = _thd_api(case_kwargs, getattr(importlib.import_module(module), name))
    assert api.check_support() is True
    assert api._device_cc == (12, 0)


def test_d192_thd_backward_requires_the_dsl_target(monkeypatch):
    from cudnn.frost import device as frost_device
    from cudnn.sdpa.bwd.api_dsl_sm100_d192 import SdpaBwdDslSm100D192

    api = _thd_api(dict(d_qk=192, d_v=128), SdpaBwdDslSm100D192)
    monkeypatch.setattr(frost_device, "compute_capability", lambda device: (11, 0))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm110", lambda: False)
    with pytest.raises(NotImplementedError, match="sm_110a"):
        api.check_support()
    monkeypatch.setattr(buffers, "_cutedsl_has_sm110", lambda: True)
    assert api.check_support() is True


def _dense_bwd_api(api_type, *, d_qk, d_v, b=2, h=4, s=512):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    from cudnn.api_base import TensorDesc

    def desc(name, width, dtype=torch.bfloat16):
        shape = (b, h, s, width)
        stride = (s * h * width, width, h * width, 1)
        return TensorDesc(dtype=dtype, shape=shape, stride=stride, stride_order=(3, 1, 2, 0), device=torch.device("cuda"), name=name)

    samples = {f"sample_{role}": desc(role, d_v if role in ("v", "o", "do", "dv") else d_qk) for role in ("q", "k", "v", "o", "do", "dq", "dk", "dv")}
    samples["sample_stats"] = TensorDesc(
        dtype=torch.float32, shape=(b, h, s, 1), stride=(h * s, s, 1, 1), stride_order=(3, 2, 1, 0), device=torch.device("cuda"), name="stats"
    )
    return api_type(**samples, is_causal=True, scale_softmax=d_qk**-0.5)


@pytest.mark.parametrize("cc", [(8, 6), (8, 9)])
def test_sm89_backward_adapter_checks_the_part_and_the_budget(monkeypatch, cc):
    """cc 8.6 and cc 8.9 take the tile rule's tiles with one Q / dO stage and no dQ staging; other parts are declined by name."""
    from cudnn.sdpa.bwd.api_dsl_sm89 import SdpaBwdDslSm89

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: cc)
    for d, tile in ((128, 64), (256, 32)):
        api = _dense_bwd_api(SdpaBwdDslSm89, d_qk=d, d_v=d)
        assert api.check_support() is True
        fixed = dict(api._native_template_overrides)
        assert (fixed["tile_q"], fixed["tile_kv"], fixed["qo_stages"], fixed["dq_smem_coalesce"]) == (tile, tile, 1, False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (8, 0))
    with pytest.raises(NotImplementedError, match="SM86 or SM89"):
        _dense_bwd_api(SdpaBwdDslSm89, d_qk=128, d_v=128).check_support()


def test_dense_d192_backward_admits_thor(monkeypatch):
    from cudnn.frost import device as frost_device
    from cudnn.sdpa.bwd.api_dsl_sm100_d192 import SdpaBwdDslSm100D192

    api = _dense_bwd_api(SdpaBwdDslSm100D192, d_qk=192, d_v=128)
    monkeypatch.setattr(buffers, "_cutedsl_has_sm110", lambda: True)
    monkeypatch.setattr(frost_device, "compute_capability", lambda device: (11, 0))
    assert api.check_support() is True
    monkeypatch.setattr(frost_device, "compute_capability", lambda device: (10, 7))
    with pytest.raises(NotImplementedError, match="SM100-106 or SM110"):
        api.check_support()
