# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The wrapper memo must never answer for operands it did not see.

The memo skips the wrapper's derivation on a repeat call. These tests pin the
property that makes that safe: the key is the operands' metadata, so anything that
changes what the derivation would produce takes a different key. In particular a
freshly allocated tensor is not trusted on account of its address -- CPython recycles
those immediately, so an identity-keyed memo would serve a stale entry to a tensor of
a different shape.
"""

from __future__ import annotations

import pytest
import torch


@pytest.fixture(autouse=True)
def require_sm100():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    major, minor = torch.cuda.get_device_capability()
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(major):
        pytest.skip("SM100 is required")


N_OUT, K, EXPERTS = 2048, 2048, 8


def _weights():
    b = torch.randn(EXPERTS, N_OUT, K, dtype=torch.bfloat16, device="cuda")
    b_ptrs = torch.tensor([b[i].data_ptr() for i in range(EXPERTS)], dtype=torch.int64, device="cuda")
    return b, b_ptrs


def _operands(m):
    return dict(
        a_tensor=torch.randn(m, K, 1, dtype=torch.bfloat16, device="cuda"),
        padded_offsets=torch.arange(m // EXPERTS, m + 1, m // EXPERTS, dtype=torch.int32, device="cuda"),
        alpha_tensor=torch.randn(EXPERTS, dtype=torch.float32, device="cuda"),
        prob_tensor=torch.linspace(0.25, 0.875, m, dtype=torch.float32, device="cuda").reshape(m, 1, 1),
    )


def _call(m, b_ptrs, a=None, operands=None):
    from cudnn import grouped_gemm_wrapper_sm100

    operands = dict(operands if operands is not None else _operands(m))
    if a is not None:
        operands["a_tensor"] = a
    return grouped_gemm_wrapper_sm100(
        **operands,
        b_ptrs=b_ptrs,
        n=N_OUT,
        b_dtype=torch.bfloat16,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
    )


@pytest.mark.L0
def test_memo_hit_matches_cold_path():
    """A memo hit produces the same bytes as the same call with the memo cleared."""
    from cudnn.gemm.cutedsl.grouped.unfused.api import _wrapper_memo

    b, b_ptrs = _weights()
    operands = _operands(2048)

    _wrapper_memo.clear()
    cold = _call(2048, b_ptrs, operands=operands)["d_tensor"].clone()
    assert _wrapper_memo, "the call should have populated the memo"
    warm = _call(2048, b_ptrs, operands=operands)["d_tensor"]

    torch.testing.assert_close(warm, cold, rtol=0, atol=0)


@pytest.mark.L0
def test_memo_misses_when_m_changes():
    """Alternating token counts with freshly built operands each step.

    Every operand is a new object per call, so their addresses are recycled; only the
    metadata in the key distinguishes the two shapes.
    """
    b, b_ptrs = _weights()
    for m in (2048, 2048, 4096, 2048, 4096, 4096, 2048, 4096):
        assert tuple(_call(m, b_ptrs)["d_tensor"].shape) == (m, N_OUT, 1)


@pytest.mark.L0
def test_memo_does_not_swallow_a_dtype_mismatch():
    """A fresh, wrongly-typed a_tensor is still rejected after the memo is warm."""
    b, b_ptrs = _weights()
    _call(2048, b_ptrs)

    bad = torch.empty(2048, K, 1, dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError):
        _call(2048, b_ptrs, a=bad)


@pytest.mark.L0
def test_memo_misses_on_a_transposed_operand():
    """Same shape and dtype, different strides -- a different key, and still rejected."""
    b, b_ptrs = _weights()
    _call(2048, b_ptrs)

    transposed = torch.randn(K, 2048, 1, dtype=torch.bfloat16, device="cuda").transpose(0, 1)
    assert tuple(transposed.shape) == (2048, K, 1)
    with pytest.raises(ValueError):
        _call(2048, b_ptrs, a=transposed)


@pytest.mark.L0
def test_glu_memo_hit_matches_cold_path():
    from cudnn import grouped_gemm_glu_wrapper_sm100
    from cudnn.gemm.cutedsl.grouped.glu.api import _glu_wrapper_memo

    m = 2048
    b, b_ptrs = _weights()
    kwargs = dict(
        a_tensor=torch.randn(m, K, 1, dtype=torch.bfloat16, device="cuda"),
        sfa_tensor=None,
        padded_offsets=torch.arange(m // EXPERTS, m + 1, m // EXPERTS, dtype=torch.int32, device="cuda"),
        alpha_tensor=torch.randn(EXPERTS, dtype=torch.float32, device="cuda"),
        prob_tensor=torch.linspace(0.25, 0.875, m, dtype=torch.float32, device="cuda").reshape(m, 1, 1),
        b_ptrs=b_ptrs,
        n=N_OUT,
        b_dtype=torch.bfloat16,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
    )

    _glu_wrapper_memo.clear()
    cold = grouped_gemm_glu_wrapper_sm100(**kwargs)["d_tensor"].clone()
    assert _glu_wrapper_memo, "the call should have populated the memo"
    warm = grouped_gemm_glu_wrapper_sm100(**kwargs)["d_tensor"]

    torch.testing.assert_close(warm, cold, rtol=0, atol=0)


@pytest.mark.L0
def test_memo_key_covers_every_wrapper_parameter():
    """Every parameter that can change the result must appear in that wrapper's memo key.

    A parameter added to a wrapper but not to its key makes two different calls collide,
    and the failure is silent: the second gets the first's compiled op and output spec.
    This caught `sf_fp8_dtype_override` going missing from the GLU key during a rebase.

    Auto-discovers every CuTeDSL wrapper that has a memo, so an op gains coverage the
    moment one is added to it and no edit here is needed.
    """
    import importlib
    import inspect
    import pkgutil
    import re

    import cudnn.gemm.cutedsl as cutedsl

    # GLU forwards linear_offset at runtime; block-scaled dGLU specializes on it.
    # current_stream is per-call state, not a cache dimension.
    NOT_CACHE_DIMENSIONS = {"current_stream"}

    checked = []
    for module_info in pkgutil.walk_packages(cutedsl.__path__, cutedsl.__name__ + "."):
        if not module_info.name.endswith(".api"):
            continue
        try:
            module = importlib.import_module(module_info.name)
        except Exception:
            continue
        for name, func in vars(module).items():
            if not (name.endswith("_wrapper_sm100") and inspect.isfunction(func)):
                continue
            try:
                source = inspect.getsource(func)
            except OSError:
                continue
            if "memo_key = (" not in source:
                continue  # no memo on this op yet
            start = source.index("memo_key = (") + len("memo_key = (")
            key_source = source[start : source.index("\n    )", start)]
            params = set(inspect.signature(func).parameters) - NOT_CACHE_DIMENSIONS
            if name != "grouped_gemm_dglu_wrapper_sm100":
                params.discard("linear_offset")
            # WGrad's streaming_signal is a per-call tensor; streaming_signal_rows, which is in the key, decides whether it is passed.
            if name == "grouped_gemm_wgrad_wrapper_sm100":
                params.discard("streaming_signal")
            missing = sorted(p for p in params if not re.search(rf"\b{p}\b", key_source))
            assert not missing, f"{name} parameters missing from its memo key: {missing}"
            checked.append(name)

    assert checked, "no memoized wrappers discovered -- the discovery logic failed"


# ---- Block-scaled (MXFP8) wrappers: glu, dglu, wgrad -----------------------------
#
# Same metadata, different data and a different valid token count (the padded_offsets
# contents) must hit the memo, and a hit must produce the bytes the cold path produces.

TENSOR_M, N_BS, K_BS, L_BS = 2048, 512, 512, 4
MXFP8 = dict(ab_dtype=torch.float8_e4m3fn, sf_dtype=torch.float8_e8m0fnu, sf_vec_size=32, m_aligned=256)


def mxfp8_inputs(group_m_list, l=L_BS, b_major="k", tensor_m=TENSOR_M):
    from gemm.cutedsl.test_grouped_gemm_swiglu_utils import allocate_grouped_gemm_input_tensors

    return allocate_grouped_gemm_input_tensors(n=N_BS, k=K_BS, l=l, group_m_list=group_m_list, permuted_m=tensor_m, b_major=b_major, **MXFP8)


def raw_bytes(tensor):
    return tensor.flatten().view(torch.uint8)


def block_scaled_result(outputs, valid_m):
    result = {}
    quantized = outputs.get("d_tensor", outputs.get("d_row_tensor")).dtype == torch.float8_e4m3fn
    for name, tensor in outputs.items():
        if tensor is None or (not quantized and name in ("d_col_tensor", "sfd_row_tensor", "sfd_col_tensor")):
            continue
        if name == "sfd_row_tensor":
            tensor = tensor[:, :, : valid_m // 128]
        elif name == "sfd_col_tensor":
            tensor = tensor[:, :, :, :, : valid_m // 128]
        elif name not in ("amax_tensor", "dbias_tensor"):
            tensor = tensor[:valid_m]
        result[name] = tensor
    return result


class CountingMemo(dict):
    """Only a memo miss stores; a hit never writes. `stores` therefore counts misses."""

    stores = 0

    def get(self, key, default=None):
        """Record the actual lookup without depending on the key tuple layout."""
        self.last_key = key
        return super().get(key, default)

    def __setitem__(self, key, value):
        self.stores += 1
        super().__setitem__(key, value)


def install_memo(monkeypatch, module, name):
    """A counting memo, with the C++ launcher out of the way: a recording answers before the memo."""
    import importlib
    import inspect

    cudnn = importlib.import_module("cudnn")
    for kind in ("", "glu_", "dglu_", "quant_", "wgrad_"):
        attr = f"grouped_gemm_{kind}wrapper_sm100"
        monkeypatch.setattr(cudnn, attr, inspect.unwrap(getattr(cudnn, attr)))
    memo = CountingMemo()
    monkeypatch.setattr(module, name, memo)
    return memo


def assert_hit_matches_cold(monkeypatch, module, memo_name, call, inputs_a, inputs_b, pick):
    memo = install_memo(monkeypatch, module, memo_name)
    call(inputs_a)
    assert memo.stores == 1 and len(memo) == 1, "the first call should miss and populate the memo"
    warm = {name: tensor.clone() for name, tensor in pick(call(inputs_b)).items()}
    assert memo.stores == 1, "the second call should hit the memo"
    memo.clear()
    cold = pick(call(inputs_b))
    assert memo.stores == 2
    assert_same_results(warm, cold)


def assert_same_results(actual, expected):
    torch.cuda.synchronize()
    assert actual.keys() == expected.keys()
    for name in actual:
        if name == "dbias_tensor":
            torch.testing.assert_close(actual[name].float(), expected[name].float(), rtol=0.02, atol=expected[name].float().abs().max().item() * 0.02)
        else:
            assert torch.equal(raw_bytes(actual[name]), raw_bytes(expected[name])), name


def glu_block_scaled_call(inputs, **overrides):
    from cudnn import grouped_gemm_glu_wrapper_sm100

    kwargs = dict(
        a_tensor=inputs["a_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        b_tensor=inputs["b_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        norm_const_tensor=inputs["norm_const_tensor"],
        prob_tensor=inputs["prob_tensor"],
        d_dtype=torch.float8_e4m3fn,
        sf_vec_size=32,
    )
    kwargs.update(overrides)
    return grouped_gemm_glu_wrapper_sm100(**kwargs)


@pytest.mark.L0
@pytest.mark.parametrize("d_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("act_func,linear_offset", [("swiglu", None), ("geglu", None), ("geglu", 0.5)])
def test_glu_block_scaled_memo_hit_matches_cold_path(monkeypatch, d_dtype, act_func, linear_offset):
    from cudnn.gemm.cutedsl.grouped.glu import api as glu_api

    inputs_a = mxfp8_inputs([256] * L_BS)
    inputs_b = mxfp8_inputs([512, 256, 512, 256])
    assert inputs_a["valid_m"] != inputs_b["valid_m"]
    call = lambda inputs: glu_block_scaled_call(inputs, d_dtype=d_dtype, act_func=act_func, linear_offset=linear_offset)
    assert_hit_matches_cold(monkeypatch, glu_api, "_glu_wrapper_memo", call, inputs_a, inputs_b, lambda out: block_scaled_result(out, inputs_b["valid_m"]))


@pytest.mark.L0
def test_glu_block_scaled_memo_misses_on_plan_time_change(monkeypatch):
    """Expert count, output dtype and operand stride order each take a different key."""
    from cudnn.gemm.cutedsl.grouped.glu import api as glu_api

    memo = install_memo(monkeypatch, glu_api, "_glu_wrapper_memo")
    glu_block_scaled_call(mxfp8_inputs([256] * L_BS))
    glu_block_scaled_call(mxfp8_inputs([256] * L_BS))
    assert memo.stores == 1

    fewer_experts = glu_block_scaled_call(mxfp8_inputs([256] * 2, l=2))
    assert memo.stores == 2 and fewer_experts["sfd_row_tensor"] is not None

    bf16_out = glu_block_scaled_call(mxfp8_inputs([256] * L_BS), d_dtype=torch.bfloat16)
    assert memo.stores == 3 and tuple(bf16_out["amax_tensor"].shape) == (L_BS, 1)

    # Same shapes and dtypes, different strides: a different key, and still rejected.
    with pytest.raises(ValueError):
        glu_block_scaled_call(mxfp8_inputs([256] * L_BS, b_major="n"))
    assert memo.stores == 3 and len(memo) == 3


def dglu_block_scaled_inputs(group_m_list):
    from gemm.cutedsl.test_grouped_gemm_dswiglu_utils import allocate_grouped_gemm_dswiglu_tensors

    inputs = mxfp8_inputs(group_m_list)
    inputs, outputs = allocate_grouped_gemm_dswiglu_tensors(
        tensor_m=TENSOR_M,
        n=N_BS,
        l=L_BS,
        ab_dtype=MXFP8["ab_dtype"],
        c_dtype=torch.bfloat16,
        d_dtype=torch.float8_e4m3fn,
        cd_major="n",
        sf_dtype=MXFP8["sf_dtype"],
        sf_vec_size=MXFP8["sf_vec_size"],
        input_tensors=inputs,
    )
    inputs["dprob_tensor"] = outputs["dprob_tensor"]
    return inputs


def dglu_block_scaled_call(inputs, **overrides):
    from cudnn import grouped_gemm_dglu_wrapper_sm100

    inputs["dprob_tensor"].zero_()
    kwargs = dict(
        a_tensor=inputs["a_tensor"],
        c_tensor=inputs["c_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        beta_tensor=inputs["beta_tensor"],
        prob_tensor=inputs["prob_tensor"],
        dprob_tensor=inputs["dprob_tensor"],
        b_tensor=inputs["b_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        norm_const_tensor=inputs["norm_const_tensor"],
        d_dtype=torch.float8_e4m3fn,
        sf_vec_size=32,
    )
    kwargs.update(overrides)
    return grouped_gemm_dglu_wrapper_sm100(**kwargs)


@pytest.mark.L0
@pytest.mark.parametrize("act_func,linear_offset", [("dswiglu", None), ("dgeglu", None), ("dgeglu", 0.5)])
def test_dglu_block_scaled_memo_hit_matches_cold_path(monkeypatch, act_func, linear_offset):
    from cudnn.gemm.cutedsl.grouped.dglu import api as dglu_api

    inputs_a = dglu_block_scaled_inputs([256] * L_BS)
    inputs_b = dglu_block_scaled_inputs([512, 256, 512, 256])
    call = lambda inputs: dglu_block_scaled_call(inputs, act_func=act_func, linear_offset=linear_offset, generate_dbias=True)
    assert_hit_matches_cold(monkeypatch, dglu_api, "_dglu_wrapper_memo", call, inputs_a, inputs_b, lambda out: block_scaled_result(out, inputs_b["valid_m"]))


@pytest.mark.L0
def test_dglu_block_scaled_memo_keys_on_linear_offset(monkeypatch):
    from cudnn.gemm.cutedsl.grouped.dglu import api as dglu_api

    memo = install_memo(monkeypatch, dglu_api, "_dglu_wrapper_memo")
    inputs = dglu_block_scaled_inputs([256] * L_BS)
    default = dglu_block_scaled_call(inputs, act_func="dgeglu")
    with pytest.raises(ValueError, match="D_row must be fp8 dtype"):
        dglu_block_scaled_call(inputs, act_func="dgeglu", d_dtype=torch.bfloat16)
    assert memo.stores == 1
    changed = dglu_block_scaled_call(inputs, act_func="dgeglu", linear_offset=0.5)
    assert memo.stores == 2
    memo.clear()
    cold = dglu_block_scaled_call(inputs, act_func="dgeglu", linear_offset=0.5)
    valid_m = inputs["valid_m"]
    assert torch.equal(raw_bytes(changed["d_row_tensor"][:valid_m]), raw_bytes(cold["d_row_tensor"][:valid_m]))
    assert not torch.equal(raw_bytes(default["d_row_tensor"][:valid_m]), raw_bytes(changed["d_row_tensor"][:valid_m]))


@pytest.mark.L0
@pytest.mark.parametrize("operation", ["glu", "dglu"])
def test_block_scaled_memo_respects_dynamic_mode(monkeypatch, operation):
    import importlib

    module = importlib.import_module(f"cudnn.gemm.cutedsl.grouped.{operation}.api")
    memo = install_memo(monkeypatch, module, f"_{operation}_wrapper_memo")
    inputs = mxfp8_inputs([256] * L_BS) if operation == "glu" else dglu_block_scaled_inputs([256] * L_BS)
    call = glu_block_scaled_call if operation == "glu" else dglu_block_scaled_call
    for mode in ("1", "True", None, "0", "1"):
        if mode is None:
            monkeypatch.delenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", raising=False)
        else:
            monkeypatch.setenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", mode)
        call(inputs)
    torch.cuda.synchronize()
    assert memo.stores == 2 and len(memo) == 2


@pytest.mark.L0
@pytest.mark.parametrize("operation", ["glu", "dglu"])
def test_block_scaled_memo_respects_overlap_margin(monkeypatch, operation):
    import importlib

    module = importlib.import_module(f"cudnn.gemm.cutedsl.grouped.{operation}.api")
    memo = install_memo(monkeypatch, module, f"_{operation}_wrapper_memo")
    monkeypatch.setattr(module, f"_cache_of_GroupedGemm{operation.capitalize()}Sm100Objects", {})
    monkeypatch.setenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "True")
    inputs = mxfp8_inputs([256] * L_BS) if operation == "glu" else dglu_block_scaled_inputs([256] * L_BS)
    call = glu_block_scaled_call if operation == "glu" else dglu_block_scaled_call
    apis = []
    for margin in ("0", "8", "0"):
        monkeypatch.setenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", margin)
        call(inputs)
        api = memo[memo.last_key][0]
        assert api._implementation.num_cluster_overlap_margin == int(margin)
        apis.append(api)
    torch.cuda.synchronize()
    assert memo.stores == 2 and len(memo) == 2
    assert apis[0] is apis[2] and apis[0] is not apis[1]


def wgrad_inputs(group_k_list):
    from gemm.cutedsl.test_grouped_gemm_wgrad_utils import allocate_grouped_gemm_wgrad_tensors, grouped_gemm_wgrad_init

    cfg = grouped_gemm_wgrad_init(
        ab_dtype=torch.float8_e4m3fn,
        wgrad_dtype=torch.bfloat16,
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
    )
    cfg["group_k_list"] = group_k_list
    return allocate_grouped_gemm_wgrad_tensors(cfg)


def wgrad_call(inputs, **overrides):
    from cudnn import grouped_gemm_wgrad_wrapper_sm100

    kwargs = dict(
        a_tensor=inputs["a_tensor"],
        b_tensor=inputs["b_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        offsets_tensor=inputs["offsets_tensor"],
        wgrad_dtype=torch.bfloat16,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
    )
    kwargs.update(overrides)
    return grouped_gemm_wgrad_wrapper_sm100(**kwargs)


@pytest.mark.L0
def test_wgrad_memo_hit_matches_cold_path(monkeypatch):
    from cudnn.gemm.cutedsl.grouped.wgrad import api as wgrad_api

    inputs_a = wgrad_inputs([256, 384])
    inputs_b = wgrad_inputs([384, 256])
    assert_hit_matches_cold(monkeypatch, wgrad_api, "_wgrad_wrapper_memo", wgrad_call, inputs_a, inputs_b, lambda out: out)


@pytest.mark.L0
def test_wgrad_memo_misses_on_plan_time_change(monkeypatch):
    from cudnn.gemm.cutedsl.grouped.wgrad import api as wgrad_api

    memo = install_memo(monkeypatch, wgrad_api, "_wgrad_wrapper_memo")
    wgrad_call(wgrad_inputs([256, 384]))
    wgrad_call(wgrad_inputs([384, 256]))
    assert memo.stores == 1
    accumulate = wgrad_call(wgrad_inputs([256, 384]), accumulate_on_output=True)
    assert memo.stores == 2
    fp16_out = wgrad_call(wgrad_inputs([256, 384]), wgrad_dtype=torch.float16)
    assert memo.stores == 3 and fp16_out["wgrad_tensor"].dtype == torch.float16 and accumulate["wgrad_tensor"].dtype == torch.bfloat16
    assert len(memo) == 3


# ---- Offsets dtype ------------------------------------------------------------------
#
# int64 offsets (the dtype torch.cumsum returns for int64 counts) compile their own
# kernel, so they take a different key, and must produce the bytes int32 offsets produce.


def quant_block_scaled_call(inputs, **overrides):
    from cudnn import grouped_gemm_quant_wrapper_sm100

    kwargs = dict(
        a_tensor=inputs["a_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        b_tensor=inputs["b_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        norm_const_tensor=inputs["norm_const_tensor"],
        prob_tensor=inputs["prob_tensor"],
        d_dtype=torch.float8_e4m3fn,
        sf_vec_size=32,
    )
    kwargs.update(overrides)
    return grouped_gemm_quant_wrapper_sm100(**kwargs)


def offsets_dtype_case(operation):
    """(api module, memo name, inputs, offsets key, call, pick) for one wrapper."""
    if operation == "unfused":
        b, b_ptrs = _weights()
        call = lambda inputs, b=b: _call(TENSOR_M, b_ptrs, operands=inputs)
        return "unfused", "_wrapper_memo", _operands(TENSOR_M), "padded_offsets", call, lambda out: {"d_tensor": out["d_tensor"]}
    if operation == "wgrad":
        return "wgrad", "_wgrad_wrapper_memo", wgrad_inputs([384, 256]), "offsets_tensor", wgrad_call, lambda out: out
    group_m_list = [512, 256, 512, 256]
    inputs = dglu_block_scaled_inputs(group_m_list) if operation == "dglu" else mxfp8_inputs(group_m_list)
    call = {"glu": glu_block_scaled_call, "dglu": dglu_block_scaled_call, "quant": quant_block_scaled_call}[operation]
    return operation, f"_{operation}_wrapper_memo", inputs, "padded_offsets_tensor", call, lambda out: block_scaled_result(out, inputs["valid_m"])


@pytest.mark.L0
@pytest.mark.parametrize("operation", ["unfused", "glu", "dglu", "quant", "wgrad"])
def test_memo_keys_on_offsets_dtype(monkeypatch, operation):
    import importlib

    module_name, memo_name, inputs, offsets_key, call, pick = offsets_dtype_case(operation)
    module = importlib.import_module(f"cudnn.gemm.cutedsl.grouped.{module_name}.api")
    memo = install_memo(monkeypatch, module, memo_name)
    assert inputs[offsets_key].dtype == torch.int32
    int32_result = {name: tensor.clone() for name, tensor in pick(call(inputs)).items()}
    int64_inputs = dict(inputs, **{offsets_key: inputs[offsets_key].to(torch.int64)})
    int64_result = dict(pick(call(int64_inputs)).items())
    assert memo.stores == 2 and len(memo) == 2
    assert_same_results(int64_result, int32_result)


@pytest.mark.L0
def test_glu_bf16_wrapper_reuses_compile_for_runtime_geglu_scalars(monkeypatch):
    """Varying runtime GeGLU scalars on BF16 reuses a single compiled kernel and hits memo on repeat/linear_offset."""
    from cudnn.gemm.cutedsl.grouped.glu import api as glu_api
    from gemm.cutedsl.test_grouped_gemm_glu_bf16_utils import (
        assert_grouped_gemm_glu_close,
        grouped_gemm_glu_bf16_reference,
        make_grouped_gemm_glu_bf16_problem,
    )

    memo = install_memo(monkeypatch, glu_api, "_glu_wrapper_memo")
    monkeypatch.setattr(glu_api, "_cache_of_GroupedGemmGluSm100Objects", {})

    compile_count = 0
    original_compile = glu_api.GroupedGemmGluSm100.compile

    def counted_compile(self, *args, **kwargs):
        nonlocal compile_count
        compile_count += 1
        return original_compile(self, *args, **kwargs)

    monkeypatch.setattr(glu_api.GroupedGemmGluSm100, "compile", counted_compile)

    problem = make_grouped_gemm_glu_bf16_problem(enable_bias=True, scale=1.0)
    common = dict(
        a_tensor=problem["a"],
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        b_tensor=problem["b"],
        sfb_tensor=None,
        bias_tensor=problem["bias"],
        prob_tensor=problem["prob"],
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        act_func="geglu",
        generate_c=True,
    )

    from cudnn import grouped_gemm_glu_wrapper_sm100

    scalar_sets = [
        dict(geglu_alpha=1.702, glu_clamp_min=-7.0, glu_clamp_max=7.0, linear_offset=1.0),
        dict(geglu_alpha=1.0, glu_clamp_min=-10.0, glu_clamp_max=10.0, linear_offset=0.0),
        # Changing only linear_offset (not in memo_key) must hit the memo and update output.
        dict(geglu_alpha=1.702, glu_clamp_min=-7.0, glu_clamp_max=7.0, linear_offset=2.0),
        # Omitting all GeGLU scalars (linear_offset=None) on a warm memo hit must reset to GPT-OSS defaults.
        dict(),
    ]
    outputs = []
    observed_memo_stores = []
    for scalars in scalar_sets:
        out = grouped_gemm_glu_wrapper_sm100(**common, **scalars)
        torch.cuda.synchronize()
        assert compile_count == 1
        observed_memo_stores.append(memo.stores)
        ref_kwargs = {"linear_offset": 1.0, **scalars}
        expected_c, expected_d = grouped_gemm_glu_bf16_reference(problem, act_func="geglu", **ref_kwargs)
        assert_grouped_gemm_glu_close(out["c_tensor"], expected_c)
        assert_grouped_gemm_glu_close(out["d_tensor"], expected_d)
        outputs.append(out["d_tensor"].clone())

    assert observed_memo_stores == [1, 2, 2, 2]
    assert len(glu_api._cache_of_GroupedGemmGluSm100Objects) == 1
    assert not torch.equal(raw_bytes(outputs[0]), raw_bytes(outputs[1]))
    assert not torch.equal(raw_bytes(outputs[0]), raw_bytes(outputs[2]))
    assert torch.equal(raw_bytes(outputs[0]), raw_bytes(outputs[3]))


@pytest.mark.L0
def test_glu_bf16_wrapper_cache_specializes_situ_beta1_only(monkeypatch):
    """BF16 SiTU-GLU compiles per situ_beta1, reuses across situ_beta2, and hits memo for both 4.0 and custom beta1."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SiTU-GLU requires SM100/SM103")

    from cudnn.gemm.cutedsl.grouped.glu import api as glu_api
    from gemm.cutedsl.test_grouped_gemm_glu_bf16_utils import (
        assert_grouped_gemm_glu_close,
        grouped_gemm_glu_bf16_reference,
        make_grouped_gemm_glu_bf16_problem,
    )

    memo = install_memo(monkeypatch, glu_api, "_glu_wrapper_memo")
    monkeypatch.setattr(glu_api, "_cache_of_GroupedGemmGluSm100Objects", {})

    compile_count = 0
    original_compile = glu_api.GroupedGemmGluSm100.compile

    def counted_compile(self, *args, **kwargs):
        nonlocal compile_count
        compile_count += 1
        return original_compile(self, *args, **kwargs)

    monkeypatch.setattr(glu_api.GroupedGemmGluSm100, "compile", counted_compile)

    problem = make_grouped_gemm_glu_bf16_problem(enable_bias=True, scale=1.0)
    common = dict(
        a_tensor=problem["a"],
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        b_tensor=problem["b"],
        sfb_tensor=None,
        bias_tensor=problem["bias"],
        prob_tensor=problem["prob"],
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        act_func="situglu",
        generate_c=True,
    )

    from cudnn import grouped_gemm_glu_wrapper_sm100

    observed_counts = []
    observed_memo_stores = []
    outputs = []
    # Starts with omitted defaults (), reuses compile for beta2=8.0, specializes beta1=2.0, then hits memo on both.
    cases = [
        dict(),
        dict(situ_beta1=4.0, situ_beta2=8.0),
        dict(situ_beta1=2.0, situ_beta2=8.0),
        dict(situ_beta1=4.0, situ_beta2=25.0),
        dict(situ_beta1=2.0, situ_beta2=8.0),
    ]
    for scalars in cases:
        out = grouped_gemm_glu_wrapper_sm100(**common, **scalars)
        torch.cuda.synchronize()
        observed_counts.append(compile_count)
        observed_memo_stores.append(memo.stores)
        expected_c, expected_d = grouped_gemm_glu_bf16_reference(
            problem,
            act_func="situglu",
            linear_offset=0.0,
            situ_beta1=scalars.get("situ_beta1", 4.0),
            situ_beta2=scalars.get("situ_beta2", 25.0),
        )
        assert_grouped_gemm_glu_close(out["c_tensor"], expected_c)
        assert_grouped_gemm_glu_close(out["d_tensor"], expected_d)
        outputs.append(out["d_tensor"].clone())

    assert observed_counts == [1, 1, 2, 2, 2]
    assert observed_memo_stores == [1, 2, 3, 3, 3]
    assert len(glu_api._cache_of_GroupedGemmGluSm100Objects) == 2
    assert not torch.equal(raw_bytes(outputs[0]), raw_bytes(outputs[1]))
    assert not torch.equal(raw_bytes(outputs[1]), raw_bytes(outputs[2]))
    assert torch.equal(raw_bytes(outputs[0]), raw_bytes(outputs[3]))
    assert torch.equal(raw_bytes(outputs[2]), raw_bytes(outputs[4]))


@pytest.mark.L0
def test_dglu_bf16_wrapper_specializes_both_situ_betas(monkeypatch):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("BF16 dsituglu requires SM100/SM103")

    from cudnn.gemm.cutedsl.grouped.dglu import api as dglu_api
    from gemm.cutedsl.test_grouped_gemm_dglu_gate_then_up import bf16_activation_inputs

    memo = install_memo(monkeypatch, dglu_api, "_dglu_wrapper_memo")
    monkeypatch.setattr(dglu_api, "_cache_of_GroupedGemmDgluSm100Objects", {})
    p, common = bf16_activation_inputs(n=128)
    # Bypass the independent C++ replay cache so this test observes the wrapper
    # memo and compiled plan selection for every invocation.
    import inspect

    call = inspect.unwrap(dglu_api.grouped_gemm_dglu_wrapper_sm100)

    def invoke(**betas):
        result = call(**common, c_tensor=p["c"], dprob_tensor=torch.zeros_like(p["dprob"]), act_func="dsituglu", d_dtype=torch.float32, **betas)
        return result["d_row_tensor"]

    first = invoke()
    second = invoke(situ_beta2=8.0)
    third = invoke(situ_beta1=2.0, situ_beta2=8.0)
    assert memo.stores == len(dglu_api._cache_of_GroupedGemmDgluSm100Objects) == 3
    assert not torch.equal(first, second)
    assert not torch.equal(second, third)
    for expected, betas in ((first, {}), (second, {"situ_beta2": 8.0}), (third, {"situ_beta1": 2.0, "situ_beta2": 8.0})):
        assert torch.equal(raw_bytes(invoke(**betas)), raw_bytes(expected))
    assert memo.stores == 3
