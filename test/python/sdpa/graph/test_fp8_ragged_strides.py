# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cudnn
import pytest
import torch

from sdpa.fp8 import exec_sdpa_fp8
from sdpa.random_config import ExecConfig, compute_packed_strides


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"])
def test_exec_config_fp8_draws_ragged_gaps_while_mxfp8_stays_packed(dtype):
    """Per-tensor FP8 ragged configs draw declared token/head gaps; MXFP8 stays packed."""
    fp8_cfg = ExecConfig(
        data_type=dtype,
        output_type=torch.float16,
        rng_geom_seed=77,
        rng_data_seed=77,
        is_infer=True,
        is_padding=True,
        is_ragged=True,
        with_ragged_token_gap=True,
        with_ragged_head_gap=True,
        batches=2,
        d_qk=128,
        d_v=128,
        s_q=64,
        s_kv=64,
        h_q=4,
        h_k=2,
        h_v=2,
        seq_len_q=[48, 32],
        seq_len_kv=[64, 40],
    )
    fp8_cfg.fill_derived_fields()
    assert any(
        getattr(fp8_cfg, f"stride_{name}") != compute_packed_strides(getattr(fp8_cfg, f"shape_{name}")) for name in ("q", "k", "v", "o")
    ), "per-tensor FP8 ragged config should draw non-packed declared strides"

    mxfp8_cfg = ExecConfig(
        data_type=dtype,
        output_type=torch.bfloat16,
        rng_geom_seed=77,
        rng_data_seed=77,
        is_infer=True,
        is_padding=True,
        is_ragged=True,
        is_mxfp8=True,
        with_ragged_token_gap=True,
        with_ragged_head_gap=True,
        batches=2,
        d_qk=128,
        d_v=128,
        s_q=64,
        s_kv=64,
        h_q=4,
        h_k=2,
        h_v=2,
        seq_len_q=[48, 32],
        seq_len_kv=[64, 40],
    )
    mxfp8_cfg.fill_derived_fields()
    for name in ("q", "k", "v", "o"):
        assert getattr(mxfp8_cfg, f"stride_{name}") == compute_packed_strides(getattr(mxfp8_cfg, f"shape_{name}"))


@pytest.mark.L0
@pytest.mark.parametrize(
    "in_dtype,out_dtype",
    [
        (torch.float8_e4m3fn, torch.float16),
        (torch.float8_e4m3fn, torch.float8_e4m3fn),
        (torch.float8_e5m2, torch.bfloat16),
    ],
    ids=["e4m3_fp16", "e4m3_e4m3", "e5m2_bf16"],
)
@pytest.mark.parametrize(
    "token_gap,head_gap",
    [(True, False), (False, True), (True, True)],
    ids=["token_gap", "head_gap", "token_and_head_gap"],
)
def test_fp8_fwd_ragged_declared_strides_L0(in_dtype, out_dtype, token_gap, head_gap, request, cudnn_handle, monkeypatch):
    """Per-tensor FP8 ragged forward through sdpa.fp8 honors declared token/head stride gaps natively."""
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 FP8 declared-stride THD verification")
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")

    cfg = ExecConfig(
        data_type=in_dtype,
        output_type=out_dtype,
        rng_geom_seed=20542,
        rng_data_seed=20542,
        is_infer=True,
        is_paged=False,
        is_padding=True,
        is_ragged=True,
        with_ragged_token_gap=token_gap,
        with_ragged_head_gap=head_gap,
        batches=3,
        d_qk=128,
        d_v=128,
        s_q=96,
        s_kv=128,
        h_q=8,
        h_k=2,
        h_v=2,
        diag_align=cudnn.diagonal_alignment.TOP_LEFT,
        right_bound=0,
        seq_len_q=[96, 0, 53],
        seq_len_kv=[128, 37, 81],
        implementation=cudnn.attention_implementation.AUTO,
    )
    cfg.fill_derived_fields()
    assert any(
        getattr(cfg, f"stride_{name}") != compute_packed_strides(getattr(cfg, f"shape_{name}")) for name in ("q", "k", "v", "o")
    ), "expected at least one non-packed stride"
    exec_sdpa_fp8(cfg, request, cudnn_handle)
