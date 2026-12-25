# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Template parameters of the SM90 FP8 decode body: the shared SM90 fields, validated against what this body serves."""

from dataclasses import asdict, dataclass

from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_E4M3, DTYPE_E5M2, DTYPE_FP16
from cudnn.sdpa.fwd.config_sm90 import TemplateParams as SharedTemplateParams


@dataclass(frozen=True)
class TemplateParams(SharedTemplateParams):
    """The shared SM90 fields; :func:`validate` names the ones this body reads."""


def page_served(page_size: int) -> bool:
    """Dense K/V (0), a page that divides the 128-key tile (at least the 8-row swizzle atom), or whole tiles per page."""
    return page_size == 0 or (8 <= page_size <= 128 and 128 % page_size == 0) or (page_size > 128 and page_size % 128 == 0)


def validate(params) -> None:
    name = "sdpa_fwd_sm90_decode_fp8"
    if params.dtype_qkv not in (DTYPE_E4M3, DTYPE_E5M2) or params.dtype_kv not in (-1, params.dtype_qkv):
        raise ValueError(f"{name} serves per-tensor FP8 (E4M3 / E5M2) Q/K/V")
    if params.dtype_o not in (-1, DTYPE_E4M3, DTYPE_E5M2, DTYPE_BF16, DTYPE_FP16):
        raise ValueError(f"{name} O dtype must be E4M3, E5M2, BF16 or FP16")
    if params.thd_varlen or params.has_sink or params.has_bias or params.batch_invariant or params.window_left is not None or params.window_right is not None:
        raise ValueError(f"{name} serves dense Q without sinks, windows, bias or the batch-invariant class")
    if params.has_score_max or params.has_score_sum_exp or params.kv_scale_th or params.o_scale:
        raise ValueError(f"{name} has no score outputs or low-bit K/V scales")
    if not page_served(params.page_size):
        raise ValueError(f"{name} pages are 8, 16, 32, 64 or a multiple of 128 tokens")
    if type(params.split_kv) is not int or not 1 <= params.split_kv <= 65535:
        raise ValueError(f"{name} split_kv must be an integer in [1, 65535]")


def from_shared(params):
    result = params if type(params) is TemplateParams else TemplateParams(**asdict(params))
    validate(result)
    return result
