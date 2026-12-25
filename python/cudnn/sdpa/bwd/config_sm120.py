# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Compile-time configuration for the FROST SM120 SDPA backward template."""

from __future__ import annotations

from dataclasses import dataclass

from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_FP16

SEQ_Q_TILES = (32, 64, 128)
SEQ_KV_TILES = (64, 128)
SUPPORTED_HEAD_DIMS = (32, 64, 128, 192, 256)
# (q_tile, kv_tile) the kernel runs at for a padded d_qk when a tile is left at
# 0. Lives here (not on the kernel class) so the family heuristics can list the
# pair as the plan's public knobs without importing the DSL.
DEFAULT_TILES = {32: (128, 64), 64: (64, 128), 128: (64, 64), 192: (32, 64), 256: (32, 64)}
ROW_ROUND = 128


def padded_head_dim(d: int) -> "int | None":
    """Smallest native kernel head-dim size >= ``d``, or ``None`` when ``d`` exceeds them all."""

    return min((b for b in SUPPORTED_HEAD_DIMS if b >= d), default=None)


def padded_head_dims(d_qk: int, d_v: int) -> "tuple[int, int] | None":
    """Native kernel head-dim sizes for a head-dim pair."""

    d_qk_pad = padded_head_dim(d_qk)
    d_v_pad = padded_head_dim(d_v)
    if d_qk_pad is None or d_v_pad is None:
        return None
    # A value head wider than the query head computes on the equal geometry of the value width: Q / K zero-fill up to it.
    d_qk_pad = max(d_qk_pad, d_v_pad)
    # Unequal dims must both be multiples of 64 (one smem swizzle).
    if d_v_pad != d_qk_pad:
        d_v_pad = max(d_v_pad, 64)
    return d_qk_pad, d_v_pad


@dataclass(frozen=True)
class TemplateParams:
    """Per-graph parameters that change the traced SM120 backward kernel.

    Tensor geometry deliberately stays out of this record. Scalar dimensions
    are inputs to the template module's per-shape ``compile()`` cache. This
    frozen record identifies the import-time specialization shared by all
    compatible shapes.
    """

    dtype_qkv: int = DTYPE_FP16
    is_causal: bool = False
    causal_top_left: bool = False
    window_size_left: int | None = None
    window_size_right: int | None = None
    deterministic: bool = False
    use_pdl: bool = True
    q_tile: int = 0
    kv_tile: int = 0
    # Padding mask: per-batch int32 lengths; seq_q is only valid with seq_kv.
    seq_kv_lens_present: bool = False
    seq_q_lens_present: bool = False
    # Sink Attention
    sink_present: bool = False
    dsink_present: bool = False
    # Deterministic two-kernel split
    det_2kernel: bool = False
    # Additive bias and its gradient output.
    bias_present: bool = False
    dbias_present: bool = False
    bias_is_fp32: bool = False
    dbias_is_fp32: bool = False
    # attn_scale <= 0: the fused kernel selects 0 for a masked logit after exp2 instead of scaling a -inf.
    signed_scale: bool = False


def validate_params(params: TemplateParams) -> None:
    """Validate the SM120 backward template specialization.

    Reachable failures should already have been rejected by the engine
    capabilities or adapter support checks; this validation is a backstop for
    direct template use.
    """

    if params.dtype_qkv not in (DTYPE_BF16, DTYPE_FP16):
        raise ValueError(f"SM120 SDPA bwd: dtype_qkv must be DTYPE_BF16 ({DTYPE_BF16}) or DTYPE_FP16 ({DTYPE_FP16}); got {params.dtype_qkv}")
    if params.causal_top_left and not params.is_causal:
        raise ValueError("SM120 SDPA bwd: causal_top_left requires is_causal=True")
    if params.window_size_left is not None and params.window_size_left < 0:
        raise ValueError(f"SM120 SDPA bwd: window_size_left must be non-negative; got {params.window_size_left}")
    if params.window_size_right is not None and params.window_size_right < 0:
        raise ValueError(f"SM120 SDPA bwd: window_size_right must be non-negative; got {params.window_size_right}")
    if params.window_size_right is not None and not params.is_causal:
        raise ValueError("SM120 SDPA bwd: window_size_right widens the causal diagonal and requires is_causal=True")
    if params.seq_q_lens_present and not params.seq_kv_lens_present:
        raise ValueError("SM120 SDPA bwd: seq_q_lens_present requires seq_kv_lens_present (padding mask)")
    if params.dsink_present and not params.sink_present:
        raise ValueError("SM120 SDPA bwd: dsink_present requires sink_present (a dSink output needs the sink logits)")
    if params.det_2kernel and not params.deterministic:
        raise ValueError("SM120 SDPA bwd: det_2kernel is a deterministic-mode split and requires deterministic=True")
    if params.det_2kernel and (params.window_size_left is not None or params.seq_kv_lens_present or params.seq_q_lens_present):
        raise ValueError("SM120 SDPA bwd: det_2kernel does not support sliding-window or padding masks (use the relay path)")
    if params.dbias_present and not params.bias_present:
        raise ValueError("SM120 SDPA bwd: dbias_present requires bias_present (a dBias output needs the bias input)")
    if (params.bias_is_fp32 and not params.bias_present) or (params.dbias_is_fp32 and not params.dbias_present):
        raise ValueError("SM120 SDPA bwd: bias_is_fp32 / dbias_is_fp32 only apply when the matching feature is present")
    if params.q_tile not in (0,) + SEQ_Q_TILES:
        raise ValueError(f"SM120 SDPA bwd: q_tile must be one of {(0,) + SEQ_Q_TILES} (0 = per-head-dim default); got {params.q_tile}")
    if params.kv_tile not in (0,) + SEQ_KV_TILES:
        raise ValueError(f"SM120 SDPA bwd: kv_tile must be one of {(0,) + SEQ_KV_TILES} (0 = per-head-dim default); got {params.kv_tile}")
