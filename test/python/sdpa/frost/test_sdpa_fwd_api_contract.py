# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Architecture-neutral public API contract tests for FROST SDPA forward."""

import inspect
from pathlib import Path

import pytest
import torch

from cudnn.sdpa.fwd.api_dsl import SdpaFwdDsl, SdpaFwdDslSm80, SdpaFwdDslSm100, SdpaFwdDslSm120


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("fp8", [False, True])
def test_compile_parameter_names_reused_across_plans_and_refreshed_for_new_entry(monkeypatch, fp8):
    """New plans share immutable function metadata, but a replaced entry cannot reuse it."""
    from types import SimpleNamespace

    def compile_entry(*, has_lse):
        pass

    def replacement(*, has_lse, has_amax):
        pass

    replacement.__name__ = compile_entry.__name__
    signature = inspect.signature
    inspected = []

    def track(entry):
        inspected.append(entry)
        return signature(entry)

    monkeypatch.setattr(inspect, "signature", track)
    km = SimpleNamespace(compile=compile_entry, compile_prepared=compile_entry)
    for _ in range(2):
        plan = SimpleNamespace(_k_mod=km, _fp8=fp8)
        assert SdpaFwdDslSm100._kernel_compile_accepts(plan) == {"has_lse"}
    assert inspected == [compile_entry]

    setattr(km, "compile_prepared" if fp8 else "compile", replacement)
    plan._kernel_accepts = None  # compile() resets this when reloading the module
    assert SdpaFwdDslSm100._kernel_compile_accepts(plan) == {"has_lse", "has_amax"}
    assert inspected == [compile_entry, replacement]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_new_constructor_parameters_follow_the_legacy_positional_prefix():
    """New optional operands must not change legacy positional bindings."""
    params = list(inspect.signature(SdpaFwdDsl.__init__).parameters)
    legacy_tail = [
        "paged_table_stride",
        "paged_table_v_stride",
        "thd_stats_padded",
    ]
    assert params[params.index("paged_table_stride") : params.index("thd_stats_padded") + 1] == legacy_tail
    extension_start = params.index("sample_amax_o")
    assert params[extension_start : extension_start + 3] == ["sample_amax_o", "pv_bf16", "stats_log2"]
    assert inspect.signature(SdpaFwdDsl.__init__).parameters["stats_log2"].default is False


@pytest.mark.L0
@pytest.mark.parametrize(
    ("api_cls", "device_cc"),
    [
        (SdpaFwdDslSm80, (8, 0)),
        (SdpaFwdDslSm100, (10, 7)),
        (SdpaFwdDslSm120, (12, 0)),
    ],
    ids=["sm80", "sm107", "sm120"],
)
def test_pv_bf16_rejects_unsupported_architectures(monkeypatch, api_cls, device_cc):
    """Only the pre-Rubin SM100 implementation may accept hybrid PV BF16."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: device_cc)
    q = torch.empty((1, 4, 128, 128), dtype=torch.float8_e4m3fn, device="cuda")
    k = torch.empty((1, 2, 128, 128), dtype=torch.float8_e4m3fn, device="cuda")
    v = torch.empty((1, 2, 128, 128), dtype=torch.bfloat16, device="cuda")
    o = torch.empty((1, 4, 128, 128), dtype=torch.bfloat16, device="cuda")
    api = api_cls(q, k, v, o, dtype_o=torch.bfloat16, pv_bf16=True)

    with pytest.raises(NotImplementedError, match="pre-Rubin SM100"):
        api.check_support()


@pytest.mark.cpu_only_test
@pytest.mark.host_only(80)
@pytest.mark.L0
def test_d192_hybrid_elides_pv_scale_factor_storage_and_transactions():
    """The hybrid D192 specialization must compile out unused P/V SF traffic."""
    kernel = Path(__file__).parents[4] / "python/cudnn/sdpa/fwd/kernels/sm100/d192_mxfp8_multi_q/kernel.py"
    source = kernel.read_text()

    assert "sP_SF = sQ_SF" in source
    assert "sV_SF = sK_SF" in source
    assert "V_SF_EXPECT_BYTES = 0 if CFG.PV_BF16 else" in source


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_hybrid_execute_elides_v_scale_factor_dummy(monkeypatch):
    """Hybrid execution specializes away the unused V scale-factor operand."""
    arguments = _prepared_mxfp8_compile_arguments(monkeypatch, pv_bf16=True)
    assert arguments["sf_q_ptr"] is not None and arguments["sf_k_ptr"] is not None
    assert arguments["sf_v_ptr"] is None


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_mxfp8_omitted_scale_o_is_compiled_out_not_a_cached_dummy(monkeypatch):
    """sdpa_mxfp8's scale_o is optional. A graph that declares none must get the
    kernel's None-specialized identity fold (constructor ``sample_scale_o=None``
    -> ``compile(has_scale_o=False)``), NEVER a cached ``torch.ones`` created on
    the first execute: when that first execute is under CUDA-graph capture the
    dummy is allocated but its fill is only captured, so an eager execute before
    the first replay reads garbage (review on #1180; Rule 8)."""
    arguments = _prepared_mxfp8_compile_arguments(monkeypatch)
    assert arguments["sf_o_ptr"] is not None
    assert arguments["scale_o_ptr"] is None
    # Append-only public signature: sample_scale_o closes the block-scale tail; the
    # ragged-Q decode leg's plan-time facts (defaulted) follow it, then the Rubin decode
    # route's width cap and the programmatic-dependent-launch switch (the public tree's
    # tail), then the score side outputs (sample_score_max / sample_score_sum_exp), then
    # the Rubin small tiles' resident-block operands and their knobs in landing order, then
    # the in-launch reduction of a split (cluster_reduce), then the batch-invariant classes' switch, then the FP8 K/V output rescale (o_scale), then the key mask and the NVFP4 / per-key K/V scale switches, then the device-chosen THD split count (split_kv_runtime), then the SM90 dense override bound (dense_bounded), then the device-resident attn_scale switch (device_scale) -- the newest tail.
    params = list(inspect.signature(SdpaFwdDsl.__init__).parameters)
    i = params.index("sample_scale_o")
    assert params[i : i + 5] == ["sample_scale_o", "ragged_divisors", "ragged_offsets_int64", "decode_q_tile_max", "use_pdl"], params[i : i + 6]
    j = params.index("sample_score_max")
    assert params[j - 1] == "use_pdl" and params[j : j + 2] == ["sample_score_max", "sample_score_sum_exp"], params[j - 1 : j + 2]
    assert params[j + 2 :] == [
        "sample_bias",
        "sample_kv_mask",
        "n_chunk",
        "bias_mode",
        "bias_stages",
        "padded_tail_form",
        "dead_subtile_quiet",
        "bias_max_form",
        "softmax_wgs",
        "swap_ab",
        "causal_exclude_own_block",
        "cluster_reduce",
        "batch_invariant",
        "o_scale",
        "sample_key_mask",
        "nvfp4_v_sf_swizzled",
        "kv_scale_th",
        "split_kv_runtime",
        "dense_bounded",
        "device_scale",
    ], params[j + 2 :]
    assert inspect.signature(SdpaFwdDsl.__init__).parameters["o_scale"].default is False
    assert inspect.signature(SdpaFwdDsl.__init__).parameters["device_scale"].default is False


def _prepared_mxfp8_compile_arguments(monkeypatch, *, pv_bf16=False):
    from types import SimpleNamespace

    import cutlass
    from cudnn.sdpa.fwd.kernels import _mxfp8_host

    captured = {}

    def capture(fn, *args, **kwargs):
        parameters = inspect.signature(fn).parameters
        captured.update(inspect.signature(fn).bind(*args, **{k: v for k, v in kwargs.items() if k in parameters}).arguments)

    monkeypatch.setattr(_mxfp8_host, "_compile_cached", capture)
    _mxfp8_host.compile_host(
        None,
        SimpleNamespace(THD_VARLEN=False, SPLIT_KV=1, PV_BF16=pv_bf16, EPILOGUE_GATE=False, O_BLOCK_SCALE=32),
        cutlass.Float8E4M3FN,
        cutlass.BFloat16,
        (512, 512, 512),
        None,
        128,
        128,
        True,
        "dense",
        sfo_geometry=(512, 0, 0, 4),
        has_scale_o=False,
    )
    return captured


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("api_cls", [SdpaFwdDslSm100, SdpaFwdDslSm120], ids=["sm100", "sm120"])
def test_block_scaled_o_keyword_reaches_every_lowering_that_advertises_it(api_cls):
    """The lowering hands ``sf_o`` to ``execute()`` for every graph whose engine
    row advertises a block-scaled O (the SM100-line and SM120-line FP8 rows).
    A class that lowers such a graph but whose ``execute()`` lacks the keyword
    passes check_support and compile, then fails every block-scaled draw at
    execute time with ``TypeError: unexpected keyword argument 'sf_o'`` -- the
    SM120 CI lane caught exactly that, invisible from an SM100 box."""
    # SM100 and SM120 also lower sdpa_mxfp8 with a block-scaled O.
    # Prepared per-tensor routes carry auxiliary buffers in their binding map;
    # only retained tensor lowerings have individual sf_o keyword arguments.
    fns = (api_cls.execute,)
    for fn in fns:
        params = inspect.signature(fn).parameters
        assert "sf_o" in params, f"{api_cls.__name__}.{fn.__name__} does not accept sf_o"
        assert params["sf_o"].default is None
    # Append-only public signature: sf_o keeps its position before later operands.
    exec_params = list(inspect.signature(api_cls.execute).parameters)
    tail = exec_params[exec_params.index("sf_o") :]
    if api_cls is SdpaFwdDslSm120:
        # Physical origins follow the existing sf_o / paged-table prefix.
        assert tail[:8] == ["sf_o", "block_table", "block_table_v", "ragged_q", "ragged_k", "ragged_v", "ragged_o", "ragged_lse"], tail
        for name in tail[1:8]:
            assert params[name].default is None
        assert tail[8:9] == ["bias_tensor"], tail
        assert params["bias_tensor"].default is None
    else:
        # SM100 appends ragged-Q offsets, score side outputs and resident-block operands.
        assert tail[:8] == ["sf_o", "ragged_q", "ragged_o", "ragged_lse", "score_max_tensor", "score_sum_exp_tensor", "bias_tensor", "kv_mask_tensor"], tail


@pytest.mark.L0
@pytest.mark.parametrize(
    ("api_cls", "device_cc"),
    [
        (SdpaFwdDslSm80, (8, 0)),
        (SdpaFwdDslSm100, (10, 0)),
        (SdpaFwdDslSm120, (12, 0)),
    ],
    ids=["sm80", "sm100", "sm120"],
)
def test_ordinary_paths_do_not_need_the_packed_fp4_dtype(monkeypatch, api_cls, device_cc):
    """``torch.float4_e2m1fn_x2`` arrived in torch 2.8 and the torch dependency group
    is unversioned: an ordinary BF16 forward must get through check_support on a
    build WITHOUT the symbol -- only a caller handing over an FP4 O may need it.
    (Review on PR #1088: eager comparisons raised AttributeError on every
    architecture, and build_plan's decline handler does not catch that.)"""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: device_cc)
    monkeypatch.delattr(torch, "float4_e2m1fn_x2", raising=False)
    q = torch.empty((1, 4, 128, 128), dtype=torch.bfloat16, device="cuda")
    k = torch.empty((1, 2, 128, 128), dtype=torch.bfloat16, device="cuda")
    v = torch.empty((1, 2, 128, 128), dtype=torch.bfloat16, device="cuda")
    o = torch.empty((1, 4, 128, 128), dtype=torch.bfloat16, device="cuda")
    api = api_cls(q, k, v, o)
    try:
        supported = api.check_support()
    except AttributeError as e:  # the one failure mode this test is about
        pytest.fail(f"{api_cls.__name__}.check_support reads torch.float4_e2m1fn_x2 eagerly: {e}")
    except (NotImplementedError, ValueError):
        return  # an arch-specific decline of this shape on this box is fine; only the eager lookup is not
    if api_cls is SdpaFwdDslSm100:
        assert supported


@pytest.fixture
def fp8_host_compiler(monkeypatch):
    import cutlass.cute as cute
    from cudnn.frost import compiled_cache

    calls = []
    monkeypatch.setattr(cute, "compile", lambda fn, *args, **kwargs: calls.append((fn, args, kwargs)) or object())
    monkeypatch.setattr(compiled_cache, "_memo_device", lambda: (0, 0))
    monkeypatch.setenv("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", "1")
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "1")
    compiled_cache.clear_memo()
    compiled_cache.reset_stats()
    yield calls, compiled_cache
    compiled_cache.clear_memo()
    compiled_cache.reset_stats()


def _compile_fp8_host(kernel, cache_key, amax_prescaled):
    import cutlass
    from types import SimpleNamespace
    from cudnn.sdpa.fwd.kernels._fp8_host import compile_host

    return compile_host(
        kernel,
        SimpleNamespace(SPLIT_KV=1, THD_VARLEN=False),
        cutlass.Float8E4M3FN,
        cutlass.BFloat16,
        False,
        cache_key,
        128,
        128,
        True,
        "dense",
        True,
        amax_prescaled=amax_prescaled,
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("amax_prescaled", [False, True])
def test_uncacheable_fp8_hosts_do_not_reuse_another_kernel(fp8_host_compiler, amax_prescaled):
    calls, cache = fp8_host_compiler
    first_kernel, second_kernel = object(), object()
    first = _compile_fp8_host(first_kernel, None, amax_prescaled)
    second = _compile_fp8_host(second_kernel, None, amax_prescaled)
    repeated = _compile_fp8_host(first_kernel, None, amax_prescaled)
    assert len(calls) == 3
    assert len({id(first), id(second), id(repeated)}) == 3
    assert cache.stats()["bypassed"] == 3 and cache.stats()["memo_hits"] == 0
    assert not cache._MEMO


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_identified_fp8_hosts_reuse_only_their_amax_variant(fp8_host_compiler):
    calls, cache = fp8_host_compiler
    kernel = object()
    ordinary = _compile_fp8_host(kernel, "fp8-test-digest", False)
    prescaled = _compile_fp8_host(kernel, "fp8-test-digest", True)
    assert ordinary is not prescaled
    assert _compile_fp8_host(kernel, "fp8-test-digest", False) is ordinary
    assert _compile_fp8_host(kernel, "fp8-test-digest", True) is prescaled
    assert len(calls) == 2 and cache.stats()["memo_hits"] == 2
    assert {part for key in cache._MEMO for part in key if isinstance(part, str) and part.startswith("fp8-test-digest")} == {
        "fp8-test-digest",
        "fp8-test-digest:amax_prescaled",
    }
