# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Two-CTA half D192/V128 geometry on SM107."""

from ....config_common import DTYPE_BF16, DTYPE_FP16, TemplateParams
from ....config_sm107 import CfgD192, TmaIters, _make_cfg_d128_family
from .contract import PACK_GQA_REQUIRES_DIVISIBLE


def make_cfg_d192(params: TemplateParams) -> tuple[CfgD192, TmaIters]:
    if params.cta_mma != 2:
        raise ValueError("SM107 D192 half multi-Q requires two CTAs")
    if params.dtype_qkv not in (DTYPE_BF16, DTYPE_FP16) or params.dtype_o not in (-1, params.dtype_qkv) or params.dtype_kv != -1:
        raise ValueError("SM107 D192 half multi-Q requires uniform FP16 or BF16")
    if params.n_chunk or params.softmax_wgs != 2:
        raise ValueError("SM107 D192 half multi-Q requires two softmax warpgroups and a single work item")
    flavor = "sm107 d192xd128 paged" if params.paged_kv else "sm107 d192xd128"
    return _make_cfg_d128_family(params, flavor=flavor, tile_k=192, tile_o=128, mxfp8=False, pack_requires_divisible=PACK_GQA_REQUIRES_DIVISIBLE)
