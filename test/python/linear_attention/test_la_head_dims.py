# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: head dimensions and grouped heads, forward and backward."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from .la_common import (  # noqa: E402
    GQA_CONFIGS,
    GROUPED_BC_CONFIGS,
    HEAD_DIMS,
    NO_BETA_VARIANTS,
    VARIANTS,
    WIDE_HEAD_DIMS,
    assert_bwd_parity,
    assert_fwd_parity,
    grouped_bc_supported,
    make_case,
    op,
    op_args,
)

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


@pytest.mark.parametrize("K,V", HEAD_DIMS + WIDE_HEAD_DIMS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_head_dims(backend, variant, K, V):
    """K/V head-dim variants; an engine that does not serve a combination declines."""
    case = make_case(variant, torch.bfloat16, T=192, K=K, V=V)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("K,V", HEAD_DIMS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_head_dims(backend, variant, K, V):
    """Backward over the full K x V head-dim matrix (with the in-kernel Q/K l2 norm
    in test_bwd_head_dims_states_varlen)."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=192, H=2, HV=4, K=K, V=V))


@pytest.mark.parametrize("K,V", HEAD_DIMS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_head_dims_states_varlen(backend, variant, K, V):
    if backend.name == "cutile" and (K, V) != (128, 128):
        pytest.skip("cuTile autotunes per shape; one head-dim pair covers it")
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=[64, 128], K=K, V=V), use_initial_state=True, use_dfs=True, l2norm=True)


@pytest.mark.parametrize("K", [32, 96])
def test_gdn_head_dim_off_the_64_blocks_declines(K):
    """No engine serves a GDN K off the 64-column blocks the cuTile backward's state pass reads whole."""
    case = make_case("gdn", torch.bfloat16, T=192, K=K)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        op("gdn")(*op_args(case))


@pytest.mark.parametrize("H,HK,HV", GQA_CONFIGS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_gqa(backend, variant, H, HK, HV):
    """Grouped heads: native K at HK == HV, the expanded-k form and shared-kv GVA (HK == HV > H); gates, O and
    states live at HO = max(H, HV)."""
    if not grouped_bc_supported(variant, H, HK, HV):
        pytest.skip(f"{variant} groups B and C together and x carries every head")
    case = make_case(variant, torch.bfloat16, T=192, H=H, HK=HK, HV=HV)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("H,HK,HV", GROUPED_BC_CONFIGS)
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
def test_fwd_gqa_grouped_bc(backend, variant, H, HK, HV):
    """Mamba-2's grouping: B and C at G groups, x and dt at H heads (HO = H)."""
    assert_fwd_parity(backend, make_case(variant, torch.bfloat16, T=192, H=H, HK=HK, HV=HV))
