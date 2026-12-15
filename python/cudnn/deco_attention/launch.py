# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Render and launch the DeCo kernel template for one device capability and switch set."""

import pathlib

from cudnn.deco_attention import knobs
from cudnn.frost.template_loader import load_template
from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_E4M3
from cudnn.sdpa.fwd.config_common import TemplateParams

_KERNEL = str(pathlib.Path(__file__).with_name("kernel.py"))
# Q'/K' rows: 192 NVFP4 channels (96 bytes) staged with a 128-byte pitch.
QK_ROW_BYTES = 128
HEAD_DIM = 128


def _params(cc, ko: str) -> TemplateParams:
    return TemplateParams(
        dtype_qkv=DTYPE_E4M3,
        dtype_o=DTYPE_BF16,
        d_flavor=HEAD_DIM,
        cta_mma=1 if "cga1" in ko.split(",") else 2,
        fused_ldtm_stat=tuple(cc) == (10, 3),
        exp2_fma_split=tuple(cc) == (10, 0),
        emit_amax_o=False,
    )


def compiled(cc):
    """The compiled launch entry for capability ``cc`` with its switch set (cached per process)."""
    ko = knobs.for_capability(cc)
    with knobs.use(ko):
        mod = load_template(_KERNEL, _params(cc, ko), tag="deco", extra_key=("deco_knobs", ko))
        return mod.compile_prepared(d_qk=QK_ROW_BYTES, d_v=HEAD_DIM, has_lse=False, has_amax=False)


def launch(fn, q_ptr, k_ptr, v_ptr, o_ptr, sf_q_ptr, sf_k_ptr, scratch_ptr, shape, q_strides, v_strides, o_strides, stream):
    """``shape`` = (B, H, S). Strides are (batch, token, head) in elements of each tensor."""
    b, h, s = shape
    fn(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        None,
        0,
        0,
        0,
        (b, h, h, s, s, 0),
        q_strides,
        q_strides,
        v_strides,
        o_strides,
        (0, 0, 0),
        0,
        1.0,  # the softmax scale (and log2 e) is folded into Q' by the prepare step
        0,
        0,
        None,
        None,
        None,
        None,
        None,
        None,
        (0, 0),
        None,
        0,
        sf_q_ptr,
        sf_k_ptr,
        None,
        (s // 128,) * 3,
        scratch_ptr,
        None,
        None,
        None,
        (0, 0, 0),
        None,
        stream,
    )
