# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Try to import TransformerEngine (>= 2.12) for MXFP8 quantization
# NOTE: TE must be imported BEFORE cudnn to avoid library loading conflicts
from looseversion import LooseVersion

import cudnn
import pytest
import torch
import math
from enum import IntEnum

from .helpers import (
    exact_equal,
    fill_sparse_small_int,
    inject_negative_score_rows,
    time_execution,
    profile_execution,
    note_frost_routing,
    ragged_live_rows,
)
from .mxfp8_ref import compute_ref, compute_ref_backward
from .random_config import mhas_random_fraction
from .mhas_fuzz import execute_forward, with_rebind
from .fp8 import BACKEND_AMAX_O_ISSUE, assert_amax_o, assert_close_fp8_grad, assert_element_cap, assert_lp_grad, block_scaled_o_sf_dims, p_code_step
from .fp16 import _apply_plan_pin, _first_visible_keys
from .softmax_knobs import LN2, prefold_factor

# Torch-only MXFP8 block quantization + F8_128x4 swizzle (replicates the
# TransformerEngine MXFP8Quantizer / tex.swizzle_scales_for_gemm_ semantics —
# see mxfp8_quant.py for the source-level derivation).  TransformerEngine is
# no longer required to run the MXFP8 SDPA tests; TE-parity of these
# primitives is covered by test_mxfp8_quant.py (which only runs when TE is
# installed).
from .mxfp8_quant import (
    pack_thd_columnwise_sf,
    quantize_to_mxfp8,
)  # noqa: F401  (re-exported; mxfp8_ref imports it from here)

# Layout support: dense-full, plus a forward THD/ragged path
# (exec_sdpa_mxfp8_thd) following the engine contract from
# frost/test_sdpa_fwd_mxfp8_sm100.py::_run_thd — packed [T, H, D] tokens with
# per-operand ragged offsets, per-sequence 128-TILE-padded SF concatenated in
# cu_seqlens order (the engine derives the packed SF extent from the buffer's
# byte size), token-major TH1 ragged Stats, and optional
# sdpa_mxfp8(max_total_seq_len_q/kv=...) totals. Ragged capacity tails are
# NaN-poisoned (GitHub #624). Dense "padded" configs remain unsupported (the
# per-batch padding mask is untested on the dense mxfp8 surface), and there is
# no THD backward engine — cfg.is_train + is_ragged skips.

# fmt: off

def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


class GraphFwdUid(IntEnum):
    q = 0
    k = 1
    v = 2
    sf_q = 5
    sf_k = 6
    sf_v = 7
    o = 3
    stats = 4
    o_amax = 12
    sink_token = 13
    scale_o = 14  # block-scaled O: the FP4 global scale (python-only input of sdpa_mxfp8)
    sf_o = 15  # block-scaled O: per-(b, h) F8_128x4 scale planes (python-only output)
    kv_seq_len = 16
    q_seq_len = 17
    k_block_table = 18
    v_block_table = 19


class GraphBwdUid(IntEnum):
    q = 100
    q_t = 101
    k = 102
    k_t = 103
    v = 104
    o = 105
    dO = 106
    dO_t = 107
    dO_f16 = 108
    stats = 109

    sf_q = 110
    sf_q_t = 111
    sf_k = 112
    sf_k_t = 113
    sf_v = 114
    sf_dO = 115
    sf_dO_t = 116

    dQ = 117
    dK = 118
    dV = 119
    dQ_amax = 120
    dK_amax = 121
    dV_amax = 122
    sink_token = 123
    dSink_token = 124
    dropout_mask = 125
    dropout_scale = 126
    dropout_scale_inv = 127

# Helper to compare tensors with detailed output
def compare_tensors(actual, expected, atol, rtol, tag, disp_elems=10):
    actual_f32 = actual.float()
    mismatches = torch.where(torch.isclose(actual_f32, expected, rtol=rtol, atol=atol, equal_nan=True) == False)
    mismatch_cnt = mismatches[0].numel()
    num_elements = torch.numel(actual)

    if mismatch_cnt != 0:
        percentage = 100 * mismatch_cnt / num_elements
        print(f"\nComparing '{tag}' using rtol={rtol:.4e}, atol={atol:.4e}")
        combined = torch.stack(mismatches, dim=-1).tolist()
        for i, index in enumerate(combined[:disp_elems]):
            idx = tuple(index)
            gpu_val = actual_f32[idx].item()
            ref_val = expected[idx].item()
            diff = gpu_val - ref_val
            print(f"  idx{index}: {tag}_gpu={gpu_val:+.6e}, {tag}_ref={ref_val:+.6e}, diff={diff:+.2e}")
        print(f"Total {mismatch_cnt:,} mismatches ({percentage:.1f}%) for '{tag}'")
    else:
        print(f"'{tag}' within tolerance (rtol={rtol}, atol={atol})")

    return mismatch_cnt

def compare_amax(actual, expected, rtol=0.02, tag="amax"):
    amax_ref = torch.amax(torch.abs(expected)).item()
    amax_gpu = torch.amax(torch.abs(actual)).item()
    amax_diff = abs(amax_gpu - amax_ref)
    amax_atol = rtol * max(amax_ref, 1.0)
    print(f"amax: gpu={amax_gpu:.6e}, ref={amax_ref:.6e}, diff={amax_diff:.2e}, tol={amax_atol:.2e} for '{tag}'")
    return amax_diff < amax_atol

def assert_close_mxfp8_grad(actual, expected, atol, rtol, tag, keys):
    """Keep the FP8 mismatch-count budget, with the same 4*atol magnitude cap on EVERY budgeted element.

    The shared comparison caps its row-budget arm only; its element-budget arm can admit an arbitrarily large
    error. Preserve the ordinary elementwise tolerance and cap any extra mismatch before either budget can accept
    it. This bounded allowance does not attribute an error to a code flip; lifting the cap would require reference
    intermediate evidence. Non-finite values on either side are never allowed.
    """
    assert_element_cap(actual, expected, atol, rtol, 4 * atol, tag)
    assert_close_fp8_grad(actual, expected, atol, rtol, tag=tag, keys=keys)

def assert_mxfp8_bwd_grads(got, emulation, exact, keys, *, atol_frac=2.0**-5, rtol=2.0**-4):
    """``assert_lp_grad`` on (dQ, dK, dV) for callers with dense real-valued operands: ``atol = atol_frac x max |emulation|``
    and every element capped at ``4 x atol``.  ``exact`` is ``compute_ref_backward(..., quantize_ds=False, quantize_p=False)``;
    ``keys`` the (dQ, dK, dV) reduction lengths (s_kv, s_q, s_q).  An all-zero emulation (attn_scale = 0) leaves layer 1 alone:
    it then requires an all-zero gradient."""
    for name, x, e, xx, k in zip(("dQ", "dK", "dV"), got, emulation, exact, keys):
        top = e.detach().float().abs().max().item()
        atol = atol_frac * top if top > 0 else None
        assert_lp_grad(x, e, xx, atol, rtol, tag=name, keys=k, element_cap=None if atol is None else 4 * atol)


def assert_o_within_one_p_code_flip(o_cmp, o_ref, atol, rtol, *, v_absmax, torch_itype, tag):
    """Magnitude cap for the budgeted O compare (assert_close_fp8_grad): its element-count branch admits a few elements
    with NO bound on their deviation, so cap every element first.  The kernel and the reference quantize P independently
    and a P*16 at an FP8 code midpoint lands one code apart; one flipped code on one key moves an O element by at most
    one code step of that key's weight (<= 1) times |v| -- so no element may deviate by more than the elementwise
    tolerance plus one P code step times max |v|.  Non-finite values fail (NaN compares false)."""
    step = p_code_step(torch_itype)
    actual, expected = o_cmp.detach().float(), o_ref.detach().float()
    diff = (actual - expected).abs()
    over = ~(diff <= atol + rtol * expected.abs() + step * v_absmax)
    assert not bool(over.any()), (
        f"{tag}: {int(over.sum().item())} element(s) beyond one P code flip: max |diff| {diff.max().item():.4f} > "
        f"{atol} + {rtol} x |ref| + {step} x max|v| {v_absmax:.3g}"
    )


def compute_mxfp8_scale_dims(s, d, block_size=32):
    """
    Compute scale tensor dimensions for MXFP8.

    For Q/K: scale the d (hidden) dimension
    For V: scale the s (sequence) dimension (BMM2 contracts on s)

    F8_128x4 reordering requires:
    - Sequence dimension padded to multiple of 128
    - Scale dimension padded to multiple of 4
    """
    d_scale = ceil_div(d, block_size)
    s_scale = ceil_div(s, block_size)

    s_padded = ceil_div(s, 128) * 128
    d_scale_padded = ceil_div(d_scale, 4) * 4
    s_scale_padded = ceil_div(s_scale, 4) * 4
    d_padded = ceil_div(d, 128) * 128  # Must be multiple of 128 for F8_128x4

    return {
        "s_padded": s_padded,
        "d_scale": d_scale,
        "d_scale_padded": d_scale_padded,
        "s_scale": s_scale,
        "s_scale_padded": s_scale_padded,
        "d_padded": d_padded,
    }



def generate_graph_fwd(b, h_q, h_k, h_v,
                       s_qo, s_kv, d_qk, d_vo, attn_scale,
                       block_size=32,
                       cudnn_itype=cudnn.data_type.FP8_E4M3,
                       cudnn_otype=cudnn.data_type.HALF,
                       left_bound=None, right_bound=None, diag_align=None,
                       with_sink_token=False,
                       with_unfuse_fma=False,
                       implementation=cudnn.attention_implementation.AUTO,
                       o_block_scale=0,
                       paged_block_size=0,
                       softmax_precision=None,
                       attn_scale_prefolded=False,
                       generate_stats=True,
                       bshd=False,
                       paged_nhd=False):
    # Compute padded dimensions for F8_128x4 scale factors
    s_q_padded = ceil_div(s_qo, 128) * 128
    s_kv_padded = ceil_div(s_kv, 128) * 128
    d_qk_scale_padded = ceil_div(ceil_div(d_qk, block_size), 4) * 4
    d_vo_padded = ceil_div(d_vo, 128) * 128
    s_kv_scale_padded = ceil_div(ceil_div(s_kv, block_size), 4) * 4
    # Paged: K/V and their descales are page pools [num_pages, H, page, .] behind
    # (b, 1, table, 1) block tables; the padding mask carries the per-batch lengths.
    is_paged = paged_block_size > 0
    b_kv, s_kv_rows = b, s_kv
    if is_paged:
        table_size = ceil_div(s_kv, paged_block_size)
        b_kv, s_kv_rows = table_size * b, paged_block_size
        s_kv_padded = paged_block_size
        s_kv_scale_padded = ceil_div(paged_block_size, block_size)

    # Build graph
    graph = cudnn.pygraph(
        io_data_type=cudnn_itype,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT
    )

    # Q, K, V, O tensors: (b, h, s, d) dims, BSHD-physical strides for the draws only the
    # FROST MXFP8 engine serves (a block-scaled O, whose sf_o output has no backend lowering,
    # and paged pools -- HND page pools for K/V, or NHD [num_pages, page, H_kv, D] pools on
    # ``paged_nhd``: ExecConfig.paged_pool_layout == "nhd") and on request (``bshd``: ExecConfig.bshd_layout,
    # the sweeps that assert FROST routing); BHSD-physical otherwise.
    bshd = bool(o_block_scale) or is_paged or bool(bshd)
    q_stride = (s_qo * h_q * d_qk, d_qk, h_q * d_qk, 1) if bshd else (h_q * s_qo * d_qk, s_qo * d_qk, d_qk, 1)
    o_stride = (s_qo * h_q * d_vo, d_vo, h_q * d_vo, 1) if bshd else (h_q * s_qo * d_vo, s_qo * d_vo, d_vo, 1)
    k_stride = (s_kv * h_k * d_qk, d_qk, h_k * d_qk, 1) if (bshd and not is_paged) else ((s_kv_rows * h_k * d_qk, d_qk, h_k * d_qk, 1) if (is_paged and paged_nhd) else (h_k * s_kv_rows * d_qk, s_kv_rows * d_qk, d_qk, 1))
    v_stride = (s_kv * h_v * d_vo, d_vo, h_v * d_vo, 1) if (bshd and not is_paged) else ((s_kv_rows * h_v * d_vo, d_vo, h_v * d_vo, 1) if (is_paged and paged_nhd) else (h_v * s_kv_rows * d_vo, s_kv_rows * d_vo, d_vo, 1))
    q = graph.tensor(
        uid=GraphFwdUid.q,
        dim=(b, h_q, s_qo, d_qk),
        stride=q_stride,
        data_type=cudnn_itype
    )
    k = graph.tensor(
        uid=GraphFwdUid.k,
        dim=(b_kv, h_k, s_kv_rows, d_qk),
        stride=k_stride,
        data_type=cudnn_itype
    )
    v = graph.tensor(
        uid=GraphFwdUid.v,
        dim=(b_kv, h_v, s_kv_rows, d_vo),
        stride=v_stride,
        data_type=cudnn_itype
    )

    # Scale factor tensors (FP8_E8M0 with F8_128x4 reordering)
    # SF_Q: [B, H_q, S_q_padded, D_scale_padded], d_scale contiguous
    sf_q_dims = (b, h_q, s_q_padded, d_qk_scale_padded)
    sf_q_strides = (h_q * s_q_padded * d_qk_scale_padded, s_q_padded * d_qk_scale_padded, d_qk_scale_padded, 1)
    sf_q = graph.tensor(
        uid=GraphFwdUid.sf_q,
        dim=sf_q_dims,
        stride=sf_q_strides,
        data_type=cudnn.data_type.FP8_E8M0,
        reordering_type=cudnn.tensor_reordering.F8_128x4
    )

    # SF_K: [B, H_k, S_kv_padded, D_scale_padded], d_scale contiguous
    sf_k_dims = (b_kv, h_k, s_kv_padded, d_qk_scale_padded)
    sf_k_strides = (h_k * s_kv_padded * d_qk_scale_padded, s_kv_padded * d_qk_scale_padded, d_qk_scale_padded, 1)
    sf_k = graph.tensor(
        uid=GraphFwdUid.sf_k,
        dim=sf_k_dims,
        stride=sf_k_strides,
        data_type=cudnn.data_type.FP8_E8M0,
        reordering_type=cudnn.tensor_reordering.F8_128x4
    )

    # SF_V: [B, H_v, S_scale_padded, D_v_padded], s_scale contiguous
    sf_v_dims = (b_kv, h_v, s_kv_scale_padded, d_vo_padded)
    sf_v_strides = (h_v * s_kv_scale_padded * d_vo_padded, s_kv_scale_padded * d_vo_padded, d_vo_padded, 1)
    sf_v = graph.tensor(
        uid=GraphFwdUid.sf_v,
        dim=sf_v_dims,
        stride=sf_v_strides,
        data_type=cudnn.data_type.FP8_E8M0,
        reordering_type=cudnn.tensor_reordering.F8_128x4
    )

    # Create sink_token tensor if needed
    sink_token = None
    if with_sink_token:
        sink_token = graph.tensor(uid=GraphFwdUid.sink_token, dim=(1, h_q, 1, 1), stride=(h_q, 1, 1, 1), data_type=cudnn.data_type.FLOAT)

    paged_kwargs = {}
    if is_paged:
        paged_kwargs = dict(
            use_padding_mask=True,
            seq_len_kv=graph.tensor(uid=GraphFwdUid.kv_seq_len, dim=(b,), stride=(1,), data_type=cudnn.data_type.INT32),
            seq_len_q=graph.tensor(uid=GraphFwdUid.q_seq_len, dim=(b,), stride=(1,), data_type=cudnn.data_type.INT32),
            paged_attention_k_table=graph.tensor(uid=GraphFwdUid.k_block_table, dim=(b, 1, table_size, 1), stride=(table_size, table_size, 1, 1), data_type=cudnn.data_type.INT32),
            paged_attention_v_table=graph.tensor(uid=GraphFwdUid.v_block_table, dim=(b, 1, table_size, 1), stride=(table_size, table_size, 1, 1), data_type=cudnn.data_type.INT32),
            paged_attention_max_seq_len_kv=s_kv,
        )

    sdpa_kwargs = dict(
        q=q, k=k, v=v,
        descale_q=sf_q, descale_k=sf_k, descale_v=sf_v,
        attn_scale=attn_scale,
        generate_stats=generate_stats,
        diagonal_alignment=diag_align if diag_align is not None else cudnn.diagonal_alignment.TOP_LEFT,
        diagonal_band_left_bound=left_bound,
        diagonal_band_right_bound=right_bound,
        sink_token=sink_token,
        unfuse_fma=with_unfuse_fma,
        implementation=implementation,
        **paged_kwargs,
    )
    # The cc 10.7 softmax levers (sdpa/softmax_knobs.py) are python-only op attributes that make the
    # node backend-unlowerable, so each is passed only when SET.  Under the fold the caller passes
    # attn_scale=None: Q already carries attn_scale * log2(e).
    if softmax_precision is not None:
        sdpa_kwargs['softmax_precision'] = softmax_precision
    if attn_scale_prefolded:
        assert attn_scale is None, "attn_scale_prefolded: leave attn_scale unset (Q carries attn_scale * log2 e)"
        sdpa_kwargs['attn_scale_prefolded'] = True
    if o_block_scale:
        # Block-scaled O: the sf_o output (per-(b, h) F8_128x4 planes) rides
        # sdpa_mxfp8 the way it rides sdpa_fp8. FP4 O carries E4M3 scales per
        # 16 d and needs scale_o (the FP4 global scale, a python-only input);
        # E4M3 O carries UE8M0 scales per 32 d and runs without a global scale.
        sf_dims = block_scaled_o_sf_dims(b, h_q, s_qo, d_vo, o_block_scale)
        sf_stride = (sf_dims[1] * sf_dims[2] * sf_dims[3], sf_dims[2] * sf_dims[3], sf_dims[3], 1)
        sf_dtype = cudnn.data_type.FP8_E4M3 if o_block_scale == 16 else cudnn.data_type.FP8_E8M0
        sdpa_kwargs['sf_o'] = graph.tensor(uid=GraphFwdUid.sf_o, dim=sf_dims, stride=sf_stride, data_type=sf_dtype)
        if o_block_scale == 16:
            sdpa_kwargs['scale_o'] = graph.tensor(uid=GraphFwdUid.scale_o, dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT)
        cudnn_otype = cudnn.data_type.FP4_E2M1 if o_block_scale == 16 else cudnn.data_type.FP8_E4M3

    # Call MXFP8 SDPA
    o, stats, amax_o = graph.sdpa_mxfp8(**sdpa_kwargs)

    # Set output tensor properties
    o.set_uid(GraphFwdUid.o).set_output(True).set_dim((b, h_q, s_qo, d_vo)).set_stride(o_stride).set_data_type(cudnn_otype)
    if generate_stats:
        stats.set_uid(GraphFwdUid.stats).set_output(True).set_dim((b, h_q, s_qo, 1)).set_stride((h_q * s_qo, s_qo, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
    amax_o.set_uid(GraphFwdUid.o_amax).set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)

    return graph


def generate_graph_bwd(b, h_q, h_k, h_v,
                       s_qo, s_kv, d_qk, d_vo,
                       attn_scale, deterministic,
                       block_size=32,
                       cudnn_itype=cudnn.data_type.FP8_E4M3,
                       cudnn_otype=cudnn.data_type.HALF,
                       left_bound=None, right_bound=None, diag_align=None,
                       with_sink_token=False, with_dropout_mask=False,
                       implementation=cudnn.attention_implementation.AUTO):
    # Compute padded dimensions for F8_128x4 scale factors
    s_qo_padded = ceil_div(s_qo, 128) * 128
    s_kv_padded = ceil_div(s_kv, 128) * 128
    d_qk_padded = ceil_div(d_qk, 128) * 128
    d_vo_padded = ceil_div(d_vo, 128) * 128
    s_qo_scale_padded = ceil_div(ceil_div(s_qo, block_size), 4) * 4
    s_kv_scale_padded = ceil_div(ceil_div(s_kv, block_size), 4) * 4
    d_qk_scale_padded = ceil_div(ceil_div(d_qk, block_size), 4) * 4
    d_vo_scale_padded = ceil_div(ceil_div(d_vo, block_size), 4) * 4

    # Create graph
    graph_bwd = cudnn.pygraph(
        io_data_type=cudnn_itype,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT
    )

    # Create input tensors with BHSD contiguous layout
    q = graph_bwd.tensor(
        uid=GraphBwdUid.q,
        dim=(b, h_q, s_qo, d_qk),
        stride=(h_q * s_qo * d_qk, s_qo * d_qk, d_qk, 1),
        data_type=cudnn_itype
    )
    q_t = graph_bwd.tensor(
        uid=GraphBwdUid.q_t,
        dim=(b, h_q, s_qo, d_qk),
        stride=(h_q * s_qo * d_qk, s_qo * d_qk, d_qk, 1),
        data_type=cudnn_itype
    )
    k = graph_bwd.tensor(
        uid=GraphBwdUid.k,
        dim=(b, h_k, s_kv, d_qk),
        stride=(h_k * s_kv * d_qk, s_kv * d_qk, d_qk, 1),
        data_type=cudnn_itype
    )
    k_t = graph_bwd.tensor(
        uid=GraphBwdUid.k_t,
        dim=(b, h_k, s_kv, d_qk),
        stride=(h_k * s_kv * d_qk, s_kv * d_qk, d_qk, 1),
        data_type=cudnn_itype
    )
    v = graph_bwd.tensor(
        uid=GraphBwdUid.v,
        dim=(b, h_v, s_kv, d_vo),
        stride=(h_v * s_kv * d_vo, s_kv * d_vo, d_vo, 1),
        data_type=cudnn_itype
    )
    o = graph_bwd.tensor(
        uid=GraphBwdUid.o,
        dim=(b, h_q, s_qo, d_vo),
        stride=(h_q * s_qo * d_vo, s_qo * d_vo, d_vo, 1),
        data_type=cudnn.data_type.BFLOAT16
    )
    dO = graph_bwd.tensor(
        uid=GraphBwdUid.dO,
        dim=(b, h_q, s_qo, d_vo),
        stride=(h_q * s_qo * d_vo, s_qo * d_vo, d_vo, 1),
        data_type=cudnn_itype
    )
    dO_t = graph_bwd.tensor(
        uid=GraphBwdUid.dO_t,
        dim=(b, h_q, s_qo, d_vo),
        stride=(h_q * s_qo * d_vo, s_qo * d_vo, d_vo, 1),
        data_type=cudnn_itype
    )
    dO_f16 = graph_bwd.tensor(
        uid=GraphBwdUid.dO_f16,
        dim=(b, h_q, s_qo, d_vo),
        stride=(h_q * s_qo * d_vo, s_qo * d_vo, d_vo, 1),
        data_type=cudnn.data_type.BFLOAT16
    )
    stats = graph_bwd.tensor(
        uid=GraphBwdUid.stats,
        dim=(b, h_q, s_qo, 1),
        stride=(s_qo * h_q, s_qo, 1, 1),
        data_type=cudnn.data_type.FLOAT
    )

    # Create scale factor tensors with E8M0 dtype and F8_128x4 reordering
    # SF_Q: [B, H_q, S_qo_padded, D_qk_scale_padded]
    sf_q_dims = (b, h_q, s_qo_padded, d_qk_scale_padded)
    sf_q_strides = (h_q * s_qo_padded * d_qk_scale_padded, s_qo_padded * d_qk_scale_padded, d_qk_scale_padded, 1)
    sf_q = graph_bwd.tensor(
        uid=GraphBwdUid.sf_q,
        dim=sf_q_dims,
        stride=sf_q_strides,
        data_type=cudnn.data_type.FP8_E8M0,
        reordering_type=cudnn.tensor_reordering.F8_128x4
    )

    # SF_Q_T: [B, H_q, S_qo_scale_padded, D_qk_padded]
    sf_q_t_dims = (b, h_q, s_qo_scale_padded, d_qk_padded)
    sf_q_t_strides = (h_q * s_qo_scale_padded * d_qk_padded, s_qo_scale_padded * d_qk_padded, d_qk_padded, 1)
    sf_q_t = graph_bwd.tensor(
        uid=GraphBwdUid.sf_q_t,
        dim=sf_q_t_dims,
        stride=sf_q_t_strides,
        data_type=cudnn.data_type.FP8_E8M0,
        reordering_type=cudnn.tensor_reordering.F8_128x4
    )

    # SF_K: [B, H_k, S_kv_padded, D_qk_scale_padded]
    sf_k_dims = (b, h_k, s_kv_padded, d_qk_scale_padded)
    sf_k_strides = (h_k * s_kv_padded * d_qk_scale_padded, s_kv_padded * d_qk_scale_padded, d_qk_scale_padded, 1)
    sf_k = graph_bwd.tensor(
        uid=GraphBwdUid.sf_k,
        dim=sf_k_dims,
        stride=sf_k_strides,
        data_type=cudnn.data_type.FP8_E8M0,
        reordering_type=cudnn.tensor_reordering.F8_128x4
    )

    # SF_K_T: [B, H_k, S_kv_scale_padded, D_qk_padded]
    sf_k_t_dims = (b, h_k, s_kv_scale_padded, d_qk_padded)
    sf_k_t_strides = (h_k * s_kv_scale_padded * d_qk_padded, s_kv_scale_padded * d_qk_padded, d_qk_padded, 1)
    sf_k_t = graph_bwd.tensor(
        uid=GraphBwdUid.sf_k_t,
        dim=sf_k_t_dims,
        stride=sf_k_t_strides,
        data_type=cudnn.data_type.FP8_E8M0,
        reordering_type=cudnn.tensor_reordering.F8_128x4
    )

    # SF_V: [B, H_v, S_kv_padded, D_vo_scale_padded]
    sf_v_dims = (b, h_v, s_kv_padded, d_vo_scale_padded)
    sf_v_strides = (h_v * s_kv_padded * d_vo_scale_padded, s_kv_padded * d_vo_scale_padded, d_vo_scale_padded, 1)
    sf_v = graph_bwd.tensor(
        uid=GraphBwdUid.sf_v,
        dim=sf_v_dims,
        stride=sf_v_strides,
        data_type=cudnn.data_type.FP8_E8M0,
        reordering_type=cudnn.tensor_reordering.F8_128x4
    )

    # SF_dO: [B, H_q, S_qo_padded, D_vo_scale_padded]
    sf_dO_dims = (b, h_q, s_qo_padded, d_vo_scale_padded)
    sf_dO_strides = (h_q * s_qo_padded * d_vo_scale_padded, s_qo_padded * d_vo_scale_padded, d_vo_scale_padded, 1)
    sf_dO = graph_bwd.tensor(
        uid=GraphBwdUid.sf_dO,
        dim=sf_dO_dims,
        stride=sf_dO_strides,
        data_type=cudnn.data_type.FP8_E8M0,
        reordering_type=cudnn.tensor_reordering.F8_128x4
    )

    # SF_dO_T: [B, H_q, S_qo_scale_padded, D_vo_padded]
    sf_dO_t_dims = (b, h_q, s_qo_scale_padded, d_vo_padded)
    sf_dO_t_strides = (h_q * s_qo_scale_padded * d_vo_padded, s_qo_scale_padded * d_vo_padded, d_vo_padded, 1)
    sf_dO_t = graph_bwd.tensor(
        uid=GraphBwdUid.sf_dO_t,
        dim=sf_dO_t_dims,
        stride=sf_dO_t_strides,
        data_type=cudnn.data_type.FP8_E8M0,
        reordering_type=cudnn.tensor_reordering.F8_128x4
    )

    # Create sink_token and dSink_token tensors if needed
    sink_token = None
    dSink_token = None
    if with_sink_token:
        sink_token = graph_bwd.tensor(uid=GraphBwdUid.sink_token, dim=(1, h_q, 1, 1), stride=(h_q, 1, 1, 1), data_type=cudnn.data_type.FLOAT)
        dSink_token = graph_bwd.tensor(uid=GraphBwdUid.dSink_token, dim=(1, h_q, 1, 1), stride=(h_q, 1, 1, 1), data_type=cudnn.data_type.FLOAT)

    dropout = None
    if with_dropout_mask:
        scalar = lambda uid: graph_bwd.tensor(uid=uid, dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT)
        mask = graph_bwd.tensor(uid=GraphBwdUid.dropout_mask, dim=(b, h_q, s_qo, s_kv), stride=(h_q * s_qo * s_kv, s_qo * s_kv, s_kv, 1), data_type=cudnn.data_type.FLOAT)
        dropout = (mask, scalar(GraphBwdUid.dropout_scale), scalar(GraphBwdUid.dropout_scale_inv))

    dQ, dK, dV, amax_dQ, amax_dK, amax_dV = graph_bwd.sdpa_mxfp8_backward(
        q=q, q_T=q_t, k=k, k_T=k_t, v=v,
        o_f16=o, dO_f16=dO_f16, dO=dO, dO_T=dO_t,
        stats=stats,
        descale_q=sf_q, descale_q_T=sf_q_t, descale_k=sf_k, descale_k_T=sf_k_t, descale_v=sf_v,
        descale_dO=sf_dO, descale_dO_T=sf_dO_t,
        attn_scale=attn_scale,
        use_deterministic_algorithm=deterministic,
        diagonal_alignment=diag_align if diag_align is not None else cudnn.diagonal_alignment.TOP_LEFT,
        left_bound=left_bound,
        right_bound=right_bound,
        sink_token=sink_token,
        dSink_token=dSink_token,
        dropout=dropout,
        implementation=implementation,
    )

    # Set output tensor properties
    dQ.set_uid(GraphBwdUid.dQ).set_output(True).set_dim((b, h_q, s_qo, d_qk)).set_stride((h_q * s_qo * d_qk, s_qo * d_qk, d_qk, 1)).set_data_type(cudnn_otype)
    dK.set_uid(GraphBwdUid.dK).set_output(True).set_dim((b, h_k, s_kv, d_qk)).set_stride((h_k * s_kv * d_qk, s_kv * d_qk, d_qk, 1)).set_data_type(cudnn_otype)
    dV.set_uid(GraphBwdUid.dV).set_output(True).set_dim((b, h_v, s_kv, d_vo)).set_stride((h_v * s_kv * d_vo, s_kv * d_vo, d_vo, 1)).set_data_type(cudnn_otype)

    amax_dQ.set_uid(GraphBwdUid.dQ_amax).set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
    amax_dK.set_uid(GraphBwdUid.dK_amax).set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
    amax_dV.set_uid(GraphBwdUid.dV_amax).set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)

    # Mark dSink_token as output if using sink_token
    if with_sink_token:
        dSink_token.set_output(True)

    return graph_bwd

def _quantize_seq(t_1hsd, h, s, d, torch_itype, block_size, *, columnwise):
    """Per-sequence MXFP8 quantization for the THD packing.

    Returns (fp8 data [1, h, s, d], per-elem dequant scale [1, h, s, d],
    SF tiles [h, n_tiles, tile_bytes] uint8) with n_tiles = ceil(s/128): the
    quantizer's F8_128x4 atom padding rounds the S extent up to a multiple of
    128, which is exactly the engine's per-sequence-TILE-padded SF layout."""
    if columnwise:
        # 4 scale rows per 128-token tile x padded d columns.
        tile_bytes = 4 * (ceil_div(d, 128) * 128)
    else:
        tile_bytes = 128 * (ceil_div(ceil_div(d, block_size), 4) * 4)
    if s == 0:
        empty = t_1hsd.new_zeros((1, h, 0, d))
        return empty.to(torch_itype), empty.float(), torch.zeros((h, 0, tile_bytes), dtype=torch.uint8, device=t_1hsd.device)
    data_d, dq_d, swz_d, data_s, dq_s, swz_s = quantize_to_mxfp8(t_1hsd, 1, h, s, d, block_size, torch_itype, with_ref=True)
    n_tiles = ceil_div(s, 128)
    # dq stays in the quantizer's raw (b*h, s, d) shape — that is what
    # mxfp8_ref.compute_ref consumes.
    if columnwise:
        return data_s, dq_s, pack_thd_columnwise_sf(swz_s, h, s, d)
    return data_d, dq_d, swz_d.view(torch.uint8).reshape(h, n_tiles, tile_bytes)


def exec_sdpa_mxfp8_thd(cfg, request, cudnn_handle):
    """Forward THD/ragged MXFP8 SDPA: packed tokens + ragged offsets + packed
    per-sequence-TILE-padded SF, per-batch lengths in plain or cu form, and
    the first-class total_q/total_kv capacities (NaN-poisoned tails)."""
    from .random_config import packed_token_capacity

    perf = request.config.getoption("--perf")
    if perf:
        pytest.skip("perf mode not wired for the mxfp8 THD path")
    if cfg.is_train:
        pytest.skip("MXFP8 SDPA not supported: no THD backward engine")
    # THD MXFP8 requires an offered FROST engine (some rows are default,
    # while others remain opt-in). The native backend passes check_support
    # for these graphs but cannot execute them (NaN output at normal shapes,
    # device hang on sub-tile shapes) — skip rather than exercise that
    # known support gap. This only READS the FE feature flag; the suite never
    # sets environment variables.
    major, minor = torch.cuda.get_device_capability()
    if not _mxfp8_frost_row_offered(major * 10 + minor):
        pytest.skip("MXFP8 THD requires an offered FROST engine (opt-in rows need CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1)")

    b = cfg.batches
    h_q, h_k, h_v = cfg.h_q, cfg.h_k, cfg.h_v
    s_q_max, s_kv_max = cfg.s_q, cfg.s_kv
    d_qk, d_vo = cfg.d_qk, cfg.d_v
    block_size = 32
    attn_scale = 1.0 / math.sqrt(d_qk)
    left_bound = getattr(cfg, 'left_bound', None)
    right_bound = getattr(cfg, 'right_bound', None)
    diag_align = getattr(cfg, 'diag_align', None)
    with_sink_token = getattr(cfg, 'with_sink_token', False)
    rescale_threshold = cfg.rescale_threshold if cfg.rescale_threshold is not None else 4.0
    # Softmax levers (see exec_sdpa_mxfp8): wired for completeness -- the cc 10.7 MXFP8 row serves no
    # THD, so the served-domain mirror never draws a non-default set here.  The THD twin always
    # requests Stats (the packed token-major Stats contract is part of what it tests).
    softmax_precision = getattr(cfg, 'softmax_precision', None)
    prefolded = bool(getattr(cfg, 'attn_scale_prefolded', False))
    attn_scale_graph = None if prefolded else attn_scale
    attn_scale_ref = LN2 if prefolded else attn_scale

    torch_itype = cfg.data_type or torch.float8_e4m3fn
    torch_otype = cfg.output_type or torch.bfloat16
    if torch_itype == torch.float8_e4m3fn:
        cudnn_itype = cudnn.data_type.FP8_E4M3
    elif torch_itype == torch.float8_e5m2:
        cudnn_itype = cudnn.data_type.FP8_E5M2
    else:
        pytest.skip(f"Unsupported input type: {torch_itype}")
    cudnn_otype = cudnn.data_type.HALF if torch_otype == torch.float16 else cudnn.data_type.BFLOAT16

    seq_len_q, seq_len_kv = list(cfg.seq_len_q), list(cfg.seq_len_kv)
    origins = getattr(cfg, "ragged_origin_rows", None) or {}
    # All-zero sides are legal configs (t_q == 0: nothing to compute; t_kv == 0:
    # every live row is dead and must come back exact 0) — no skipping.
    t_q, t_kv = sum(seq_len_q), sum(seq_len_kv)
    max_t_q = cfg.total_q or packed_token_capacity(seq_len_q)
    max_t_kv = cfg.total_kv or packed_token_capacity(seq_len_kv)

    cu_q, cu_kv = [0], [0]
    for s in seq_len_q:
        cu_q.append(cu_q[-1] + s)
    for s in seq_len_kv:
        cu_kv.append(cu_kv[-1] + s)

    # Per-sequence data gen + quantization; pack tokens and SF tiles in
    # cu_seqlens order (Q/K rowwise, V columnwise — same as the dense path).
    rng_data = torch.Generator(device="cuda").manual_seed(cfg.rng_data_seed)
    q8_seqs, k8_seqs, v8_seqs, dqq_seqs, dqk_seqs, dqv_seqs = [], [], [], [], [], []
    sfq_seqs, sfk_seqs, sfv_seqs = [], [], []
    for i in range(b):
        s_q_i, s_kv_i = seq_len_q[i], seq_len_kv[i]
        q_f32 = torch.empty(1, h_q, s_q_i, d_qk, dtype=torch.float32, device="cuda")
        k_f32 = torch.empty(1, h_k, s_kv_i, d_qk, dtype=torch.float32, device="cuda")
        v_f32 = torch.empty(1, h_v, s_kv_i, d_vo, dtype=torch.float32, device="cuda")
        if s_q_i:
            fill_sparse_small_int(q_f32, rng_data, sparsity=0.8, abs_max=2)
        if s_kv_i:
            fill_sparse_small_int(k_f32, rng_data, sparsity=0.8, abs_max=2)
            fill_sparse_small_int(v_f32, rng_data, sparsity=0.8, abs_max=2)
        if s_q_i and s_kv_i:
            # keep a few q rows in the deeply-negative-score regime; must run
            # before quantization (same contract as the dense path)
            inject_negative_score_rows(q_f32, k_f32, rng_data, attn_scale=attn_scale)
        if prefolded:
            q_f32.mul_(prefold_factor(attn_scale))  # pre-folded contract, before quantization (no rng)
        q8, dqq, sfq = _quantize_seq(q_f32, h_q, s_q_i, d_qk, torch_itype, block_size, columnwise=False)
        k8, dqk, sfk = _quantize_seq(k_f32, h_k, s_kv_i, d_qk, torch_itype, block_size, columnwise=False)
        v8, dqv, sfv = _quantize_seq(v_f32, h_v, s_kv_i, d_vo, torch_itype, block_size, columnwise=True)
        q8_seqs.append(q8); k8_seqs.append(k8); v8_seqs.append(v8)
        dqq_seqs.append(dqq); dqk_seqs.append(dqk); dqv_seqs.append(dqv)
        sfq_seqs.append(sfq); sfk_seqs.append(sfk); sfv_seqs.append(sfv)

    def _pack_tokens(x8_seqs, h, d, capacity_tokens, dt, rows=None):
        # [1,h,s,d] per sequence -> packed [T,h,d] tokens in a
        # capacity-tokens buffer whose tail is NaN-poisoned (GitHub #624).
        # With zero live tokens the whole buffer is poison — legal, since the
        # clamped descriptors must never read it.
        stor = torch.full((capacity_tokens * h * d,), float("nan"), device="cuda", dtype=torch.float32).to(dt)
        if rows is not None:
            for start, x in zip(rows, x8_seqs):
                payload = x.squeeze(0).permute(1, 0, 2).reshape(-1)
                stor[start * h * d : start * h * d + payload.numel()].copy_(payload)
            return stor
        pieces = [x.squeeze(0).permute(1, 0, 2).reshape(-1) for x in x8_seqs if x.numel()]
        if pieces:
            packed = torch.cat(pieces)
            stor[: packed.numel()] = packed
        return stor

    q_stor = _pack_tokens(q8_seqs, h_q, d_qk, max_t_q, torch_itype, origins.get("q"))
    k_stor = _pack_tokens(k8_seqs, h_k, d_qk, max_t_kv, torch_itype, origins.get("k"))
    v_stor = _pack_tokens(v8_seqs, h_v, d_vo, max_t_kv, torch_itype, origins.get("v"))
    # Packed SF: [h, total_tiles, tile_bytes] — per head, the sequences' tiles
    # in cu_seqlens order. The buffer is EXACTLY the packed layout (the engine
    # derives the packed tile extent from its byte size).
    def _nonempty_sf(sf, h):
        # Zero live tiles (all sequences empty on this side) still needs a real
        # device allocation to bind; one zeroed TILE is never read because the
        # engine's packed extent follows cu[B] == 0.
        if sf.shape[1] == 0:
            return torch.zeros((h, 1, sf.shape[2]), dtype=torch.uint8, device="cuda")
        return sf

    sfq_pk = _nonempty_sf(torch.cat(sfq_seqs, dim=1).contiguous(), h_q)
    sfk_pk = _nonempty_sf(torch.cat(sfk_seqs, dim=1).contiguous(), h_k)
    sfv_pk = _nonempty_sf(torch.cat(sfv_seqs, dim=1).contiguous(), h_v)

    o_stor = torch.full((max_t_q * h_q * d_vo,), float("nan"), device="cuda", dtype=torch.float32).to(torch_otype)
    stats_stor = torch.full((max_t_q * h_q,), float("nan"), dtype=torch.float32, device="cuda")
    amax_o_gpu = torch.full((1, 1, 1, 1), float("nan"), dtype=torch.float32, device="cuda")  # NaN: never-written is visible

    stride_q = (s_q_max * h_q * d_qk, d_qk, h_q * d_qk, 1)
    stride_k = (s_kv_max * h_k * d_qk, d_qk, h_k * d_qk, 1)
    stride_v = (s_kv_max * h_v * d_vo, d_vo, h_v * d_vo, 1)
    stride_o = (s_q_max * h_q * d_vo, d_vo, h_q * d_vo, 1)

    seq_len_q_gpu = torch.tensor(seq_len_q, dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    seq_len_kv_gpu = torch.tensor(seq_len_kv, dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    cu_q_gpu = torch.tensor(cu_q, dtype=torch.int32, device="cuda").view(b + 1, 1, 1, 1)
    cu_kv_gpu = torch.tensor(cu_kv, dtype=torch.int32, device="cuda").view(b + 1, 1, 1, 1)
    ro_q = (torch.tensor(origins.get("q", cu_q), dtype=torch.int64, device="cuda") * h_q * d_qk).view(b + 1, 1, 1, 1)
    ro_k = (torch.tensor(origins.get("k", cu_kv), dtype=torch.int64, device="cuda") * h_k * d_qk).view(b + 1, 1, 1, 1)
    ro_v = (torch.tensor(origins.get("v", cu_kv), dtype=torch.int64, device="cuda") * h_v * d_vo).view(b + 1, 1, 1, 1)
    ro_o = (torch.tensor(origins.get("o", cu_q), dtype=torch.int64, device="cuda") * h_q * d_vo).view(b + 1, 1, 1, 1)
    ro_stats = (torch.tensor(origins.get("stats", cu_q), dtype=torch.int64, device="cuda") * h_q).view(b + 1, 1, 1, 1)

    try:
        graph = cudnn.pygraph(io_data_type=cudnn_itype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        tq = graph.tensor(dim=(b, h_q, s_q_max, d_qk), stride=stride_q, data_type=cudnn_itype, name="q")
        tk = graph.tensor(dim=(b, h_k, s_kv_max, d_qk), stride=stride_k, data_type=cudnn_itype, name="k")
        tv = graph.tensor(dim=(b, h_v, s_kv_max, d_vo), stride=stride_v, data_type=cudnn_itype, name="v")
        len_q_t = graph.tensor_like(cu_q_gpu if cfg.is_cu_seq_len else seq_len_q_gpu)
        len_kv_t = graph.tensor_like(cu_kv_gpu if cfg.is_cu_seq_len else seq_len_kv_gpu)
        t_ro_q, t_ro_k, t_ro_v, t_ro_o = (graph.tensor_like(ro_q) for _ in range(4))
        tq.set_ragged_offset(t_ro_q)
        tk.set_ragged_offset(t_ro_k)
        tv.set_ragged_offset(t_ro_v)

        def _sf_tensor(dims):
            # Dense-capacity declaration; the bound buffer holds the PACKED layout.
            return graph.tensor(
                dim=dims,
                stride=(dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1),
                data_type=cudnn.data_type.FP8_E8M0,
                reordering_type=cudnn.tensor_reordering.F8_128x4,
            )

        d_qk_sc = ceil_div(ceil_div(d_qk, block_size), 4) * 4
        d_vo_pad = ceil_div(d_vo, 128) * 128
        sf_q_t = _sf_tensor((b, h_q, ceil_div(s_q_max, 128) * 128, d_qk_sc))
        sf_k_t = _sf_tensor((b, h_k, ceil_div(s_kv_max, 128) * 128, d_qk_sc))
        sf_v_t = _sf_tensor((b, h_v, ceil_div(s_kv_max, 128) * 4, d_vo_pad))

        sdpa_kwargs = dict(
            q=tq, k=tk, v=tv,
            descale_q=sf_q_t, descale_k=sf_k_t, descale_v=sf_v_t,
            attn_scale=attn_scale_graph,
            generate_stats=True,
            use_padding_mask=True,
            diagonal_alignment=diag_align if diag_align is not None else cudnn.diagonal_alignment.TOP_LEFT,
            diagonal_band_left_bound=left_bound,
            diagonal_band_right_bound=right_bound,
            unfuse_fma=getattr(cfg, 'with_unfuse_fma', False),
            implementation=cfg.implementation,
        )
        if softmax_precision is not None:
            sdpa_kwargs["softmax_precision"] = softmax_precision  # python-only op attribute: pass only when SET
        if prefolded:
            sdpa_kwargs["attn_scale_prefolded"] = True
        if cfg.is_cu_seq_len:
            sdpa_kwargs.update(cu_seq_len_q=len_q_t, cu_seq_len_kv=len_kv_t)
        else:
            sdpa_kwargs.update(seq_len_q=len_q_t, seq_len_kv=len_kv_t)
        if cfg.declare_total_seq_len:
            sdpa_kwargs.update(max_total_seq_len_q=max_t_q, max_total_seq_len_kv=max_t_kv)

        sink_token_gpu = None
        if with_sink_token:
            rng_sink = torch.Generator(device="cuda").manual_seed(cfg.rng_data_seed + 1000)
            sink_token_gpu = torch.randn((1, h_q, 1, 1), dtype=torch.float32, device="cuda", generator=rng_sink) * 0.5
            sink_t = graph.tensor_like(sink_token_gpu)
            sdpa_kwargs["sink_token"] = sink_t

        o_t, stats_t, amax_o_t = graph.sdpa_mxfp8(**sdpa_kwargs)
        o_t.set_output(True).set_dim((b, h_q, s_q_max, d_vo)).set_stride(stride_o).set_data_type(cudnn_otype)
        o_t.set_ragged_offset(t_ro_o)
        amax_o_t.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
        # Ragged Stats: packed token-major TH1 ([t, h]; offsets = cu_q * h_q).
        stats_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        stats_t.set_dim((b, h_q, s_q_max, 1)).set_stride((s_q_max * h_q, 1, h_q, 1))
        t_ro_stats = graph.tensor_like(ro_stats, name="stats_ro")
        stats_t.set_ragged_offset(t_ro_stats)

        graph.validate()
        graph.build_operation_graph()
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        # The native backend check_support-accepts THD MXFP8 it cannot execute, so no random plan here.
        _apply_plan_pin(graph, cfg, fuzz=False)
        graph.check_support()
        graph.build_plans()
        note_frost_routing(graph, label="mxfp8-fwd")
    except cudnn.cudnnGraphNotSupportedError as e:
        pytest.skip(f"MXFP8 SDPA not supported: {e}")
    except Exception as e:
        # NOT_SUPPORTED can also surface at build_plans/finalize AFTER
        # check_support accepted the graph (backend support-check gap);
        # that is a waive, not a harness error.
        if "CUDNN_STATUS_NOT_SUPPORTED" in str(e):
            pytest.skip(f"MXFP8 SDPA not supported (at finalize): {e}")
        pytest.fail(f"Error building MXFP8 THD SDPA graph: {e}")

    # If the FROST engine declined this config, auto-selection falls back to
    # the native backend — which check_support-accepts THD mxfp8 graphs it
    # cannot execute (NaN output / device hang). Never run that path.
    if getattr(graph, "selected_engine", None) is None:
        pytest.skip("MXFP8 THD graph fell back to the native backend (FROST engine declined); native cannot execute THD mxfp8")

    # Bind packed (T, H, D) views so the THD binder can observe token/head
    # strides without requiring a dense (b, h, s_max, d) allocation. These
    # zero-copy views retain the full capacity, including NaN-poisoned tails.
    variant_pack = {
        tq: q_stor.view(max_t_q, h_q, d_qk),
        tk: k_stor.view(max_t_kv, h_k, d_qk),
        tv: v_stor.view(max_t_kv, h_v, d_vo),
        sf_q_t: sfq_pk, sf_k_t: sfk_pk, sf_v_t: sfv_pk,
        len_q_t: cu_q_gpu if cfg.is_cu_seq_len else seq_len_q_gpu,
        len_kv_t: cu_kv_gpu if cfg.is_cu_seq_len else seq_len_kv_gpu,
        t_ro_q: ro_q, t_ro_k: ro_k, t_ro_v: ro_v, t_ro_o: ro_o,
        t_ro_stats: ro_stats,
        o_t: o_stor.view(max_t_q, h_q, d_vo),
        stats_t: stats_stor,
        amax_o_t: amax_o_gpu,
    }
    if with_sink_token:
        variant_pack[sink_t] = sink_token_gpu

    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    execute_forward(graph, variant_pack, workspace, cudnn_handle)
    torch.cuda.synchronize()

    # Per-sequence reference through the shared mxfp8 reference; compare the
    # packed live tokens only (dead rows from zero-length KV must be exact 0,
    # their Stats are engine-conventional and skipped).
    err = 0
    o_out = o_stor.reshape(max_t_q, h_q, d_vo)
    lse_out = stats_stor.reshape(max_t_q, h_q)
    live_o = ragged_live_rows(seq_len_q, max_t_q, origins.get("o"), device=o_out.device)
    if origins:
        live_stats = ragged_live_rows(seq_len_q, max_t_q, origins.get("stats"), device=lse_out.device)
        assert torch.isnan(o_out[~live_o]).all(), "O wrote physical padding"
        assert torch.isnan(lse_out[~live_stats]).all(), "Stats wrote physical padding"
    amax_ref = 0.0
    for i in range(b):
        lo = origins.get("o", cu_q)[i]
        hi = lo + seq_len_q[i]
        if lo == hi:
            continue
        o_rows = o_out[lo:hi]
        if seq_len_kv[i] == 0:
            err += compare_tensors(o_rows, torch.zeros_like(o_rows, dtype=torch.float32), 0.0, 0.0, f"output[seq{i}, dead]")
            continue
        o_ref32, stats_ref = compute_ref(
            q8_seqs[i], k8_seqs[i], v8_seqs[i],
            dqq_seqs[i], dqk_seqs[i], dqv_seqs[i], attn_scale_ref,
            torch_itype=torch_itype, output_type=torch.float32,
            left_bound=left_bound, right_bound=right_bound, diag_align=diag_align,
            sink_token=sink_token_gpu, rescale_threshold=rescale_threshold)
        o_ref = o_ref32.to(torch_otype).float()  # what compute_ref(output_type=torch_otype) returns
        amax_ref = max(amax_ref, o_ref32.abs().max().item())  # the pre-cast fp32 amax, Amax_O's quantity
        # [1,h,s,d] -> packed [s,h,d]; [1,h,s,1] -> [s,h]
        # O: the fp8 harness's midpoint-flip budget (assert_close_fp8_grad) -- the kernel and the reference quantize
        # P independently, so a P*16 within ~1e-6 (f32 chain) or one f16 ulp (softmax_precision=HALF, whose exponent
        # argument is rounded to f16 first) of an FP8 code midpoint lands one code apart (25 % of P in e5m2) and moves
        # the fed O row by one code step x |v|; rare, bounded, not a defect.  Stats keep the strict compare.
        o_ref_rows = o_ref.squeeze(0).permute(1, 0, 2).float()
        assert_o_within_one_p_code_flip(o_rows, o_ref_rows, 0.12, 0.20, v_absmax=dqv_seqs[i].float().abs().max().item(), torch_itype=torch_itype, tag=f"output[seq{i}]")
        assert_close_fp8_grad(o_rows, o_ref_rows, 0.12, 0.20, tag=f"output[seq{i}]", keys=int(seq_len_kv[i]))
        stats_start = origins.get("stats", cu_q)[i]
        err += compare_tensors(lse_out[stats_start:stats_start + seq_len_q[i]], stats_ref.squeeze(0).squeeze(-1).permute(1, 0), 0.05, 0.05, f"stats[seq{i}]")
    assert err == 0, f"THD mismatch: {err} elements differ"
    # Amax_O over the packed live tokens (dead rows are exact 0 on both sides, checked above): the fp32 reference amax
    # and the kernel's own stored O.  THD is FROST-only here (the backend fallback skipped above), so no waiver.
    assert_amax_o(amax_o_gpu, amax_ref, torch_itype=torch_itype, torch_otype=torch_otype, o_gpu=o_out[live_o])


def _kv_tail_masked_or_whole(s_qo, s_kv, right_bound, diag_align):
    """Mirror of the FROST MXFP8 engine's S_kv rule (engines._band_covers_kv_tail):
    a KV tail that is not a whole 128-tile is served only when the causal band
    provably masks every column >= S_kv -- top-left: s_q + right_bound <= s_kv;
    bottom-right: plain causal (right_bound == 0)."""
    if s_kv % 128 == 0:
        return True
    if right_bound is None:
        return False
    if diag_align == cudnn.diagonal_alignment.BOTTOM_RIGHT:
        return right_bound == 0
    return s_qo + right_bound <= s_kv


def _mxfp8_block_scaled_engine_covers(sm, o_block_scale):
    """Whether a FROST MXFP8 forward engine row serves this block-scaled O on this arch
    (``engines.py`` is the source of truth: both block sizes on the SM100 and SM107
    lines; the 32-element MXFP8 O only on SM120, so an NVFP4 draw there must fold)."""
    from cudnn.sdpa.fwd import engines

    return any(
        c.is_mxfp8 and c.phase == "prefill" and o_block_scale in c.o_block_scales and c.sm_lo <= sm <= c.sm_hi
        for c in (spec.capabilities for spec in engines.ENGINE_SPECS)
    )


def _mxfp8_frost_row_offered(sm):
    """Whether the manifest OFFERS a FROST MXFP8 forward row covering ``sm`` in this process (the SM107 and SM120 rows
    and the SM100 MXFP8 owners are default candidates) AND that row can admit a graph
    on this device: every row needs a CuTe DSL at the FROST floor (python/cudnn/AGENTS.md Rule 7 -- without one the row
    declines), and on cc 10.7 the row additionally needs a build with the sm_107a target (the public 4.7.0 wheel lacks
    it, and the row then declines through ``cutedsl_arch_requirement_error``), so the mirror requires both.  sf_o has no
    backend lowering, so a draw is admitted only where a row that can serve it is actually on offer; an admitted draw
    the row declines is a FAILURE."""
    from cudnn.engines.manifest import MANIFEST
    from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_state, cutedsl_too_old
    from cudnn.sdpa.fwd import engines

    offered = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    if not any(
        s.name in offered and s.capabilities.is_mxfp8 and s.capabilities.phase == "prefill" and s.capabilities.sm_lo <= sm <= s.capabilities.sm_hi
        for s in engines.ENGINE_SPECS
    ):
        return False
    installed, version = cutedsl_state()
    if not installed or cutedsl_too_old(version):
        return False  # no usable DSL: the row declines before any target question is asked
    if sm == 107:
        return cutedsl_arch_requirement_error((10, 7)) is None
    return True


def block_scaled_o_draw(o_block_scale, *, sm, is_infer, is_paged, with_unfuse_fma, d_qk, d_vo, s_qo, s_kv, right_bound, diag_align, engines_enabled=None, has_fp4=None):
    """The ``o_block_scale`` a drawn config actually runs with: the draw itself where
    the FROST d128 MXFP8 epilogue serves it, else 0 (a plain MXFP8 forward).

    Mirrors the engine's rules, so a draw admitted here and then declined is a
    FAILURE, not a waive: an MXFP8 engine row for this arch (and a FROST MXFP8
    forward row covering the arch OFFERED by the manifest -- by default on cc 10.0-10.7),
    a dense unpaged inference forward, no
    backend-only ``unfuse_fma``, d_qk = d_v = 128, a KV tail that is a whole 128-tile
    or covered by the causal band, and the packed FP4 dtype for the NVFP4 mode. Pure
    function (``sm`` = 10 * major + minor); ``test_mxfp8_block_scaled_fold.py`` pins it."""
    if not o_block_scale:
        return 0
    engines_enabled = _mxfp8_frost_row_offered(sm) if engines_enabled is None else engines_enabled
    has_fp4 = hasattr(torch, "float4_e2m1fn_x2") if has_fp4 is None else has_fp4
    if not (
        engines_enabled
        and _mxfp8_block_scaled_engine_covers(sm, o_block_scale)
        and is_infer
        and not is_paged
        and not with_unfuse_fma
        and d_qk == 128
        and d_vo == 128
        and _kv_tail_masked_or_whole(s_qo, s_kv, right_bound, diag_align)
    ):
        return 0
    if o_block_scale == 16 and not has_fp4:
        return 0  # the packed FP4 dtype arrived in torch 2.8; older builds run the draw as plain mxfp8
    return o_block_scale


@with_rebind
def exec_sdpa_mxfp8(cfg, request, cudnn_handle, *, plan_pin=None):
    """Execute MXFP8 SDPA test.

    ``plan_pin``: ``callable(graph)`` run on the dense forward graph after ``create_execution_plans`` and before
    ``check_support`` (select_plan / create_execution_plan / deselect_engines for the explicit-selection tests); it
    must raise through ``pytest.fail``, not ``assert``, because the build block below turns a plain exception into
    "Error building ..."; the THD twin ignores it."""
    if request.config.option.dryrun:
        pytest.skip("dry run mode")
    if getattr(cfg, 'is_ragged', False):
        return exec_sdpa_mxfp8_thd(cfg, request, cudnn_handle)
    perf = request.config.getoption("--perf")

    cudnn_version = LooseVersion(cudnn.backend_version_string())

    # Extract config
    b = cfg.batches
    h_q, h_k, h_v = cfg.h_q, cfg.h_k, cfg.h_v
    s_qo, s_kv = cfg.s_q, cfg.s_kv
    d_qk, d_vo = cfg.d_qk, cfg.d_v
    block_size = 32

    attn_scale = 1.0 / math.sqrt(d_qk)
    deterministic = getattr(cfg, 'is_determin', False)
    left_bound  = getattr(cfg, 'left_bound', None)
    right_bound = getattr(cfg, 'right_bound', None)
    diag_align  = getattr(cfg, 'diag_align', None)
    with_sink_token = getattr(cfg, 'with_sink_token', False)
    with_unfuse_fma = getattr(cfg, 'with_unfuse_fma', False)
    rescale_threshold = cfg.rescale_threshold if hasattr(cfg, 'rescale_threshold') and cfg.rescale_threshold is not None else 4.0
    # Softmax levers (sdpa/softmax_knobs.py).  Under the fold the fp32 Q is pre-multiplied by
    # attn_scale * log2(e) BEFORE quantization (after inject_negative_score_rows, which needs the
    # unfolded scale), the op gets attn_scale=None, and the reference evaluates
    # softmax(ln2 * S_folded) = 2^S_folded on that same quantized Q.
    softmax_precision = getattr(cfg, 'softmax_precision', None)
    prefolded = bool(getattr(cfg, 'attn_scale_prefolded', False))
    attn_scale_graph = None if prefolded else attn_scale
    attn_scale_ref = LN2 if prefolded else attn_scale
    # Forward Stats: always with the backward (it consumes them); an inference forward omits them on
    # an explicit cfg.fwd_stats=False (the stats-less kernel specialization).
    generate_stats = bool(cfg.is_train or getattr(cfg, 'fwd_stats', None) is not False)

    is_paged = bool(getattr(cfg, "is_paged", False))
    paged_block_size = int(cfg.block_size) if is_paged else 0
    # BSHD-physical Q/K/V/O: the FROST MXFP8 rows' layout.  Legacy rule: the block-scaled-O and paged
    # draws (below); cfg.bshd_layout asks for it on every dense forward (inference only: the backward
    # graph declares BHSD).
    bshd_layout = bool(getattr(cfg, "bshd_layout", False))
    assert not bshd_layout or cfg.is_infer, "bshd_layout is forward-only (the MXFP8 backward graph declares BHSD)"
    if is_paged:
        assert cfg.is_infer, "paged MXFP8 is forward-only"
        # A padded draw carries per-batch lengths; a full one binds every batch at its maximum.
        seq_len_q_list = list(cfg.seq_len_q) if cfg.seq_len_q else [s_qo] * b
        seq_len_kv_list = list(cfg.seq_len_kv) if cfg.seq_len_kv else [s_kv] * b

    # Get input/output types from config
    torch_itype = cfg.data_type if hasattr(cfg, 'data_type') and cfg.data_type else torch.float8_e4m3fn
    torch_otype = cfg.output_type if hasattr(cfg, 'output_type') and cfg.output_type else torch.bfloat16

    # Block-scaled O (sf_o): run the draw where the FROST d128 MXFP8 epilogue
    # serves it (block_scaled_o_draw mirrors the engine rows: arch range, dense
    # unpaged inference forward, no unfuse_fma, d = 128, KV-tail rule) -- laid
    # out BSHD-physical, see generate_graph_fwd. Elsewhere the draw folds to a
    # plain MXFP8 forward: the sf_o output has no backend lowering, so an
    # admitted draw that is declined below is a failure, not a waive.
    cc = torch.cuda.get_device_capability()
    o_block_scale = block_scaled_o_draw(
        int(getattr(cfg, 'o_block_scale', 0) or 0),
        sm=10 * cc[0] + cc[1],
        is_infer=cfg.is_infer,
        is_paged=getattr(cfg, 'is_paged', False),
        with_unfuse_fma=with_unfuse_fma,
        d_qk=d_qk,
        d_vo=d_vo,
        s_qo=s_qo,
        s_kv=s_kv,
        right_bound=right_bound,
        diag_align=diag_align,
    )
    if o_block_scale:
        # The quantized O container is E4M3 (mxfp8 out) or the E2M1 byte container
        # (nvfp4); the reference stays fp32 and is compared after dequantization.
        torch_otype = torch.float8_e4m3fn

    # Map torch types to cudnn types
    if torch_itype == torch.float8_e4m3fn:
        cudnn_itype = cudnn.data_type.FP8_E4M3
    elif torch_itype == torch.float8_e5m2:
        cudnn_itype = cudnn.data_type.FP8_E5M2
    else:
        pytest.skip(f"Unsupported input type: {torch_itype}")
    if torch_otype == torch.float16:
        cudnn_otype = cudnn.data_type.HALF
    elif torch_otype in (torch.float8_e4m3fn, torch.float8_e5m2) and cfg.is_infer and not o_block_scale:
        # An FP8 O on the inference path is declared as such (the FROST MXFP8 rows' out_dtypes): the reference is cast
        # to it below and Amax_O is checked against the stored FP8 O -- not collapsed to a bf16 declaration.
        cudnn_otype = cudnn.data_type.FP8_E4M3 if torch_otype == torch.float8_e4m3fn else cudnn.data_type.FP8_E5M2
    else:
        cudnn_otype = cudnn.data_type.BFLOAT16  # (a block-scaled O: generate_graph_fwd declares the E4M3 / E2M1 container itself)

    # Build forward graph
    try:
        graph_fwd = generate_graph_fwd(
            b, h_q, h_k, h_v,
            s_qo, s_kv, d_qk, d_vo, attn_scale_graph,
            block_size,
            cudnn_itype, cudnn_otype,
            left_bound=left_bound, right_bound=right_bound, diag_align=diag_align,
            with_sink_token=with_sink_token,
            with_unfuse_fma=with_unfuse_fma,
            implementation=cfg.implementation,
            o_block_scale=o_block_scale,
            paged_block_size=paged_block_size,
            softmax_precision=softmax_precision,
            attn_scale_prefolded=prefolded,
            generate_stats=generate_stats,
            bshd=bshd_layout,
            paged_nhd=getattr(cfg, "paged_pool_layout", None) == "nhd",
        )
        graph_fwd.validate()
        graph_fwd.build_operation_graph()
        graph_fwd.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        if plan_pin is not None:
            plan_pin(graph_fwd)
        _apply_plan_pin(graph_fwd, cfg, fuzz=plan_pin is None)  # ExecConfig.plan_pin (shared with the f16 harness): an explicit backend / FROST knob-set selection, strict
        graph_fwd.check_support()
        graph_fwd.build_plans()
        note_frost_routing(graph_fwd, label="mxfp8-fwd")
    except cudnn.cudnnGraphNotSupportedError as e:
        if o_block_scale:
            # The fold above mirrors the FROST MXFP8 engine's rules, so a decline
            # of an admitted block-scaled draw is a regression (or a stale mirror).
            pytest.fail(f"block-scaled O draw (o_block_scale={o_block_scale}) declined: {e}")
        pytest.skip(f"MXFP8 SDPA not supported: {e}")
    except Exception as e:
        # NOT_SUPPORTED can also surface at build_plans/finalize AFTER
        # check_support accepted the graph (backend support-check gap);
        # that is a waive, not a harness error.
        if "CUDNN_STATUS_NOT_SUPPORTED" in str(e):
            pytest.skip(f"MXFP8 SDPA not supported (at finalize): {e}")
        pytest.fail(f"Error building MXFP8 SDPA graph: {e}")

    def plan_backward():
        # Build backward graph
        try:
            graph_bwd = generate_graph_bwd(
                b, h_q, h_k, h_v,
                s_qo, s_kv, d_qk, d_vo, attn_scale_ref,
                deterministic, block_size,
                cudnn_itype, cudnn_otype,
                left_bound=left_bound, right_bound=right_bound, diag_align=diag_align,
                with_sink_token=with_sink_token,
                implementation=getattr(cfg, "bwd_implementation", cudnn.attention_implementation.AUTO),
            )
            graph_bwd.validate()
            graph_bwd.build_operation_graph()
            graph_bwd.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
            graph_bwd.check_support()
            graph_bwd.build_plans()
            note_frost_routing(graph_bwd, label="mxfp8-bwd")
        except cudnn.cudnnGraphNotSupportedError as e:
            pytest.skip(f"MXFP8 SDPA not supported: {e}")
        except Exception as e:
            # NOT_SUPPORTED can also surface at build_plans/finalize AFTER
            # check_support accepted the graph (backend support-check gap);
            # that is a waive, not a harness error.
            if "CUDNN_STATUS_NOT_SUPPORTED" in str(e):
                pytest.skip(f"MXFP8 SDPA not supported (at finalize): {e}")
            pytest.fail(f"Error building MXFP8 SDPA graph: {e}")
        return graph_bwd

    # Full runs check the forward output even when backward will decline.
    graph_bwd = plan_backward() if not cfg.is_infer and mhas_random_fraction() < 1 else None

    rng_data = torch.Generator(device="cuda").manual_seed(cfg.rng_data_seed)
    q_f32 = torch.empty(b, h_q, s_qo, d_qk, dtype=torch.float32, device="cuda")
    fill_sparse_small_int(q_f32, rng_data, sparsity=0.8, abs_max=2)
    k_f32 = torch.empty(b, h_k, s_kv, d_qk, dtype=torch.float32, device="cuda")
    fill_sparse_small_int(k_f32, rng_data, sparsity=0.8, abs_max=2)
    if not perf:
        # keep at least a few q rows in the deeply-negative-score regime (see
        # inject_negative_score_rows); must run before mxfp8 quantization
        inject_negative_score_rows(q_f32, k_f32, rng_data, attn_scale=attn_scale)
    if prefolded:
        # The pre-folded contract: the fp32 Q carries attn_scale * log2(e) before its block
        # quantization, so the kernel's raw QK^T is a log2-domain score (no rng consumed here).
        q_f32.mul_(prefold_factor(attn_scale))
    v_f32 = torch.empty(b, h_v, s_kv, d_vo, dtype=torch.float32, device="cuda")
    fill_sparse_small_int(v_f32, rng_data, sparsity=0.8, abs_max=2)

    q_fp8_d, sf_q_d_ref, sf_q_d_swizzle, q_fp8_s, sf_q_s_ref, sf_q_s_swizzle = quantize_to_mxfp8(q_f32, b, h_q, s_qo, d_qk, block_size, torch_itype, with_ref=not perf)
    if is_paged:
        # Quantize the pools (pool index p*b + batch, the harness's paging order) and fold back to the
        # dense reference operands: page boundaries are 32-aligned, so the per-32 groups match dense.
        nblocks = ceil_div(s_kv, paged_block_size)
        num_pages = nblocks * b

        def _to_pool(x):
            pad = nblocks * paged_block_size - s_kv
            if pad:
                x = torch.cat((x, torch.zeros(b, x.shape[1], pad, x.shape[3], device="cuda", dtype=x.dtype)), dim=2)
            return torch.cat(x.chunk(nblocks, dim=2), dim=0)

        def _to_dense(pool):
            return torch.cat(pool.chunk(nblocks, dim=0), dim=2)[:, :, :s_kv].contiguous()

        k_pool_fp8, sf_k_pool_ref, sf_k_d_swizzle, *_ = quantize_to_mxfp8(_to_pool(k_f32), num_pages, h_k, paged_block_size, d_qk, block_size, torch_itype, with_ref=not perf)
        # V: optionally behind its OWN pool permutation -- pool slot v_slot[i] holds logical page i (= p*b + batch).  V is
        # quantized in PHYSICAL slot order, so the plane-major SF bytes come out right for the physical pool and no byte
        # surgery is needed (quantization is page-local: each page's values are the same in any slot).
        v_slot = torch.arange(num_pages, device="cuda")
        if getattr(cfg, "paged_distinct_v_table", False):
            v_slot = torch.randperm(num_pages, generator=torch.Generator().manual_seed(int(cfg.rng_geom_seed or 0) + 7)).to("cuda")
        v_pool_logical = _to_pool(v_f32)
        v_pool_in = torch.empty_like(v_pool_logical)
        v_pool_in[v_slot] = v_pool_logical
        _, _, _, v_pool_fp8, sf_v_pool_ref, sf_v_s_swizzle = quantize_to_mxfp8(v_pool_in, num_pages, h_v, paged_block_size, d_vo, block_size, torch_itype, with_ref=not perf)
        k_fp8_d = _to_dense(k_pool_fp8)
        v_fp8_s = _to_dense(v_pool_fp8[v_slot])
        sf_k_d_ref = sf_v_s_ref = None
        if not perf:
            sf_k_d_ref = _to_dense(sf_k_pool_ref.reshape(num_pages, h_k, paged_block_size, d_qk)).reshape(b * h_k, s_kv, d_qk)
            sf_v_s_ref = _to_dense(sf_v_pool_ref.reshape(num_pages, h_v, paged_block_size, d_vo)[v_slot]).reshape(b * h_v, s_kv, d_vo)
        block_table_gpu = torch.empty((b, 1, nblocks, 1), device="cuda", dtype=torch.int32)
        block_table_gpu.copy_(torch.arange(num_pages, device="cuda", dtype=torch.int32).reshape(nblocks, 1, b, 1).transpose(0, 2))
        # The logical page id (K's slot) -> V's physical slot; the identity without the lever (one table bound twice).
        block_table_v_gpu = v_slot.to(torch.int32)[block_table_gpu.long()] if getattr(cfg, "paged_distinct_v_table", False) else block_table_gpu
        poison_pages = []  # (batch, page): pages no per-batch length reaches, and (opt-in) pages wholly before the window
        if getattr(cfg, "paged_nan_dead_pages", False):
            poison_pages += [(bi, p) for bi, L in enumerate(seq_len_kv_list) for p in range(ceil_div(int(L), paged_block_size), nblocks)]
        if getattr(cfg, "paged_nan_before_window", False):
            poison_pages += [(bi, p) for bi, first in enumerate(_first_visible_keys(cfg)) for p in range(min(int(first) // paged_block_size, nblocks))]
        if poison_pages:
            # Dead pool pages (no per-batch length reaches them) and pages wholly before the window: NaN data, 0xFF (E8M0 NaN)
            # scales -- the kernel promises TMA-OOB page -1 there (mirror of fp8.create_paged_container_and_block_table's opt-in poison).  The dense
            # reference operands above are already extracted, so only the bound pools are poisoned.  K SF: one slab of
            # h_k * (page / 128) F8_128x4 atom sets per page; V SF: D-plane-major ACROSS THE POOL, group (page*KH + head)*m + tile.
            m = paged_block_size // 128
            planes = ceil_div(d_vo, 128)
            sfk_pages = sf_k_d_swizzle.view(torch.uint8).reshape(num_pages, -1)
            sfv_groups = sf_v_s_swizzle.view(torch.uint8).reshape(planes, num_pages * h_v * m, -1)
            assert sfk_pages.data_ptr() == sf_k_d_swizzle.data_ptr() and sfv_groups.data_ptr() == sf_v_s_swizzle.data_ptr(), "SF views must alias the bound bytes"
            v_slot_list = v_slot.tolist()
            for bi, p in poison_pages:
                slot_k = p * b + bi
                slot_v = v_slot_list[slot_k]
                k_pool_fp8[slot_k] = float("nan")
                v_pool_fp8[slot_v] = float("nan")
                sfk_pages[slot_k] = 0xFF
                sfv_groups[:, slot_v * h_v * m : (slot_v + 1) * h_v * m] = 0xFF
        if getattr(cfg, "paged_pool_layout", None) == "nhd":
            # NHD pools: the same [num_pages, H_kv, page, D] dims over (page, head)-major storage -- EXACTLY the strides
            # generate_graph_fwd declares.  Built explicitly rather than by .permute().contiguous(): at H_kv == 1 torch treats
            # the permuted view as already contiguous (no copy), the pool would keep its HND strides, and the native pool
            # binder rejects a binding whose strides disagree with the NHD declaration (even on a size-1 head axis).
            def _to_nhd(pool):
                nhd = torch.empty((pool.shape[0], pool.shape[2], pool.shape[1], pool.shape[3]), dtype=pool.dtype, device=pool.device).permute(0, 2, 1, 3)
                nhd.copy_(pool)
                return nhd

            k_pool_fp8 = _to_nhd(k_pool_fp8)
            v_pool_fp8 = _to_nhd(v_pool_fp8)
    else:
        k_fp8_d, sf_k_d_ref, sf_k_d_swizzle, k_fp8_s, sf_k_s_ref, sf_k_s_swizzle = quantize_to_mxfp8(k_f32, b, h_k, s_kv, d_qk, block_size, torch_itype, with_ref=not perf)
        v_fp8_d, sf_v_d_ref, sf_v_d_swizzle, v_fp8_s, sf_v_s_ref, sf_v_s_swizzle = quantize_to_mxfp8(v_f32, b, h_v, s_kv, d_vo, block_size, torch_itype, with_ref=not perf)
        if o_block_scale or bshd_layout:
            # The graph declared BSHD-physical Q/K/V for this draw (see generate_graph_fwd);
            # the per-(b, h) F8_128x4 scale planes are layout-independent.
            q_fp8_d, k_fp8_d, v_fp8_s = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q_fp8_d, k_fp8_d, v_fp8_s))

    # Generate sink_token if needed (ExecConfig.sink_token_value pins one logit for every head: +3 dominant, -120 absent)
    sink_token_gpu = None
    if with_sink_token:
        if getattr(cfg, "sink_token_value", None) is not None:
            sink_token_gpu = torch.full((1, h_q, 1, 1), float(cfg.sink_token_value), dtype=torch.float32, device="cuda")
        else:
            rng_sink = torch.Generator(device="cuda").manual_seed(cfg.rng_data_seed + 1000)
            sink_token_gpu = torch.randn((1, h_q, 1, 1), dtype=torch.float32, device="cuda", generator=rng_sink) * 0.5

    # Allocate output tensors
    if o_block_scale == 16:
        o_gpu = torch.full((b, s_qo, h_q, d_vo // 2), 0x7F, dtype=torch.uint8, device="cuda").view(torch.float4_e2m1fn_x2).transpose(1, 2)
    elif o_block_scale:
        o_gpu = torch.full((b, s_qo, h_q, d_vo), float('nan'), dtype=torch_otype, device="cuda").transpose(1, 2)
    elif bshd_layout:
        o_gpu = torch.empty(b, s_qo, h_q, d_vo, dtype=torch_otype, device="cuda").transpose(1, 2)  # BSHD-physical, as the graph declares
    else:
        o_gpu = torch.empty(b, h_q, s_qo, d_vo, dtype=torch_otype, device="cuda")
    if is_paged:  # BSHD-physical Q/O, as the graph declares
        q_fp8_d = q_fp8_d.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
        o_gpu = torch.empty(b, s_qo, h_q, d_vo, dtype=torch_otype, device="cuda").permute(0, 2, 1, 3)
    stats_gpu = torch.empty(b, h_q, s_qo, 1, dtype=torch.float32, device="cuda")
    if is_paged:  # NaN, so a padded row the kernel skips cannot pass the O := 0 / LSE := -inf checks
        o_gpu.fill_(float("nan"))
        stats_gpu.fill_(float("nan"))
    amax_o_gpu = torch.full((1, 1, 1, 1), float("nan"), dtype=torch.float32, device="cuda")  # NaN: never-written is visible

    sf_o_gpu = scale_o_gpu = None
    o_ref32 = stats_ref32 = None
    o_scale_val = 1.0
    if o_block_scale:
        sf_o_gpu = torch.full(block_scaled_o_sf_dims(b, h_q, s_qo, d_vo, o_block_scale), 0xAA, dtype=torch.uint8, device="cuda")
        if not perf:
            # fp32 reference up front: the FP4 global scale is set from its amax.
            o_ref32, stats_ref32 = compute_ref(q_fp8_d, k_fp8_d, v_fp8_s, sf_q_d_ref, sf_k_d_ref, sf_v_s_ref, attn_scale_ref,
                                               torch_itype=torch_itype, output_type=torch.float32,
                                               left_bound=left_bound, right_bound=right_bound, diag_align=diag_align,
                                               sink_token=sink_token_gpu, rescale_threshold=rescale_threshold)
        if o_block_scale == 16:
            # NVFP4 global scale: put the tensor amax at half the top of the
            # E4M3 x E2M1 range (block scale <= 448 when the block amax / 6 is scaled by it).
            if o_ref32 is not None:
                o_scale_val = (448.0 * 6.0) / max(o_ref32.abs().max().item(), 1e-6) * 0.5
            scale_o_gpu = torch.tensor([[[[o_scale_val]]]], dtype=torch.float32, device="cuda")

    # Build variant pack
    variant_pack = {
        int(GraphFwdUid.q): q_fp8_d,
        int(GraphFwdUid.k): k_fp8_d,
        int(GraphFwdUid.v): v_fp8_s,
        int(GraphFwdUid.sf_q): sf_q_d_swizzle,
        int(GraphFwdUid.sf_k): sf_k_d_swizzle,
        int(GraphFwdUid.sf_v): sf_v_s_swizzle,
        int(GraphFwdUid.o): o_gpu,
        int(GraphFwdUid.stats): stats_gpu,
        int(GraphFwdUid.o_amax): amax_o_gpu,
    }
    if not generate_stats:
        del variant_pack[int(GraphFwdUid.stats)]  # the stats-less forward declares no Stats output
    if with_sink_token:
        variant_pack[int(GraphFwdUid.sink_token)] = sink_token_gpu
    if o_block_scale:
        variant_pack[int(GraphFwdUid.sf_o)] = sf_o_gpu
        if scale_o_gpu is not None:
            variant_pack[int(GraphFwdUid.scale_o)] = scale_o_gpu
    if is_paged:
        variant_pack[int(GraphFwdUid.k)] = k_pool_fp8
        variant_pack[int(GraphFwdUid.v)] = v_pool_fp8
        variant_pack[int(GraphFwdUid.kv_seq_len)] = torch.tensor(seq_len_kv_list, device="cuda", dtype=torch.int32)
        variant_pack[int(GraphFwdUid.q_seq_len)] = torch.tensor(seq_len_q_list, device="cuda", dtype=torch.int32)
        variant_pack[int(GraphFwdUid.k_block_table)] = block_table_gpu
        variant_pack[int(GraphFwdUid.v_block_table)] = block_table_v_gpu

    # Execute
    workspace = torch.empty(max(graph_fwd.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    if perf:
        times_ms = time_execution(graph_fwd.execute, variant_pack, workspace, cudnn_handle)
        print(f"@@@@ MXFP8 Fwd graph_fwd.execute avg_time_ms={times_ms.mean().item():.3f}")
        profile_execution(graph_fwd.execute, variant_pack, workspace, cudnn_handle)
    execute_forward(graph_fwd, variant_pack, workspace, cudnn_handle)
    torch.cuda.synchronize()
    # Amax_O on a backend-served graph: a known backend defect xfails that check only (see BACKEND_AMAX_O_ISSUE).
    amax_known_issue = BACKEND_AMAX_O_ISSUE if getattr(graph_fwd, "selected_engine", None) is None else None

    o_f16 = o_gpu
    stats_bwd = stats_gpu
    if not perf and o_block_scale:
        from .block_scale_o_ref import dequant_block_scaled_o, quantize_o_mxfp8, quantize_o_nvfp4

        o_ref, stats_ref = o_ref32, stats_ref32
        o_f16 = o_ref.to(torch.bfloat16)
        stats_bwd = stats_ref
        # The kernel's O is compared after dequantization, in scale_o units: within
        # the MXFP8 pipeline tolerance plus three times the pure block-quantization
        # floor of the reference itself; every per-plane pad row past s_q zero;
        # Amax_O the pre-scale amax (the API divides the global scale back out).
        c_pad = block_scaled_o_sf_dims(b, h_q, s_qo, d_vo, o_block_scale)[3]
        o_deq, sf_pad_ok = dequant_block_scaled_o(o_gpu, sf_o_gpu, o_block_scale, "planes", b, h_q, s_qo, d_vo, c_pad)
        o_ref_scaled = o_ref * o_scale_val
        _, _, ref_q = (quantize_o_nvfp4 if o_block_scale == 16 else quantize_o_mxfp8)(o_ref_scaled)
        assert not torch.isnan(o_deq).any(), "NaN in dequantized block-scaled O"
        assert sf_pad_ok, "sf_o pad rows past s_q must be zero"
        floor = (ref_q - o_ref_scaled).abs().max().item()
        atol = max((0.125 if torch_itype == torch.float8_e5m2 else 0.12) * o_scale_val, 3.0 * floor)
        assert_close_fp8_grad(o_deq, o_ref_scaled, atol, 0.2, tag="O(block-scaled)", keys=s_kv)
        if generate_stats:
            error = compare_tensors(stats_gpu, stats_ref, 0.05, 0.05, "stats")
            assert error == 0, f"stats mismatch: {error} elements differ"
        # Amax_O: the pre-scale amax in O's units (the API divides the FP4 global scale back out); the stored O is
        # block-quantized, so only the reference fact applies.
        assert_amax_o(amax_o_gpu, o_ref32.abs().max().item(), torch_itype=torch_itype, torch_otype=torch_otype, tag="Amax_O(block-scaled, pre-scale)", known_issue=amax_known_issue)
    elif not perf:
        padding = None
        if is_paged:
            padding = (torch.tensor(seq_len_q_list, device="cuda", dtype=torch.int32), torch.tensor(seq_len_kv_list, device="cuda", dtype=torch.int32))
        o_ref32, stats_ref = compute_ref(q_fp8_d, k_fp8_d, v_fp8_s, sf_q_d_ref, sf_k_d_ref, sf_v_s_ref, attn_scale_ref,
                                         torch_itype=torch_itype, output_type=torch.float32,
                                         left_bound=left_bound, right_bound=right_bound, diag_align=diag_align,
                                         sink_token=sink_token_gpu, rescale_threshold=rescale_threshold, padding=padding)
        o_ref = o_ref32.to(torch_otype).float()  # what compute_ref(output_type=torch_otype) returns
        o_f16 = o_ref.to(torch.bfloat16)
        stats_bwd = stats_ref
        o_cmp, stats_cmp = o_gpu, stats_gpu
        if is_paged:
            # Padded (dead) query rows: the engine writes O := 0 / LSE := -inf there. Check that,
            # then compare the live rows against the reference.
            dead_q = (torch.arange(s_qo, device="cuda")[None, :] >= padding[0][:, None]).view(b, 1, s_qo, 1)
            assert not o_gpu.float()[dead_q.expand(b, h_q, s_qo, d_vo)].any(), "padded query rows must write O := 0"
            if generate_stats:
                assert torch.isneginf(stats_gpu[dead_q.expand(b, h_q, s_qo, 1)]).all(), "padded query rows must write LSE := -inf"
            o_ref = o_ref.masked_fill(dead_q, 0)
            o_ref32 = o_ref32.masked_fill(dead_q, 0)
            stats_cmp = stats_gpu.masked_fill(dead_q, 0)
            stats_ref = stats_ref.masked_fill(dead_q, 0)
        # O: the fp8 harness's midpoint-flip budget (assert_close_fp8_grad; see the THD compare above) -- a P*16 at an FP8
        # code midpoint rounds to different codes on the two sides (one f16 ulp of the exponent argument under
        # softmax_precision=HALF: CI cc 10.7 e5m2 d512 row with P*16 = 9.0076 -> codes 8 vs 10, O off by 0.16 where
        # the two live keys cancel); the budget is 1e-5 of the elements or the row cap.  Stats keep the strict compare.
        assert_o_within_one_p_code_flip(o_cmp, o_ref, 0.12, 0.20, v_absmax=v_f32.abs().max().item(), torch_itype=torch_itype, tag="output")
        assert_close_fp8_grad(o_cmp, o_ref, 0.12, 0.20, tag="output", keys=s_kv)
        if generate_stats:
            error = compare_tensors(stats_cmp, stats_ref, 0.05, 0.05, "stats")
            assert error == 0, f"stats mismatch: {error} elements differ"
        # Amax_O: the max |O| the kernel wrote before the cast to O's dtype -- against the fp32 reference (one P code
        # step) and against the kernel's own stored O (its dtype's rounding); the paged dead rows are zero on both.
        assert_amax_o(amax_o_gpu, o_ref32.abs().max().item(), torch_itype=torch_itype, torch_otype=torch_otype, o_gpu=o_cmp, known_issue=amax_known_issue)

    if not cfg.is_infer:
        dO_f32 = torch.empty(b, h_q, s_qo, d_vo, dtype=torch.float32, device="cuda")
        fill_sparse_small_int(dO_f32, rng_data, sparsity=0.8, abs_max=2)
        dO_fp8_d, sf_dO_d_ref, sf_dO_d_swizzle, dO_fp8_s, sf_dO_s_ref, sf_dO_s_swizzle = quantize_to_mxfp8(dO_f32, b, h_q, s_qo, d_vo, block_size, torch_itype, with_ref=not perf)

        dO_f16 = dO_f32.to(torch.bfloat16)

        if graph_bwd is None:
            graph_bwd = plan_backward()

        # Allocate backward output tensors
        dQ_gpu = torch.empty(b, h_q, s_qo, d_qk, dtype=torch_otype, device="cuda")
        dK_gpu = torch.empty(b, h_k, s_kv, d_qk, dtype=torch_otype, device="cuda")
        dV_gpu = torch.empty(b, h_v, s_kv, d_vo, dtype=torch_otype, device="cuda")
        dQ_amax_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float32, device="cuda")
        dK_amax_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float32, device="cuda")
        dV_amax_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float32, device="cuda")
        dSink_token_gpu = None
        if with_sink_token:
            dSink_token_gpu = torch.zeros(1, h_q, 1, 1, dtype=torch.float32, device="cuda")

        # Build backward variant pack
        variant_pack_bwd = {
            int(GraphBwdUid.q): q_fp8_d,
            int(GraphBwdUid.q_t): q_fp8_s,
            int(GraphBwdUid.k): k_fp8_d,
            int(GraphBwdUid.k_t): k_fp8_s,
            int(GraphBwdUid.v): v_fp8_d,
            int(GraphBwdUid.o): o_f16,
            int(GraphBwdUid.dO): dO_fp8_d,
            int(GraphBwdUid.dO_t): dO_fp8_s,
            int(GraphBwdUid.dO_f16): dO_f16,
            int(GraphBwdUid.stats): stats_bwd,
            int(GraphBwdUid.sf_q): sf_q_d_swizzle,
            int(GraphBwdUid.sf_q_t): sf_q_s_swizzle,
            int(GraphBwdUid.sf_k): sf_k_d_swizzle,
            int(GraphBwdUid.sf_k_t): sf_k_s_swizzle,
            int(GraphBwdUid.sf_v): sf_v_d_swizzle,
            int(GraphBwdUid.sf_dO): sf_dO_d_swizzle,
            int(GraphBwdUid.sf_dO_t): sf_dO_s_swizzle,
            int(GraphBwdUid.dQ): dQ_gpu,
            int(GraphBwdUid.dK): dK_gpu,
            int(GraphBwdUid.dV): dV_gpu,
            int(GraphBwdUid.dQ_amax): dQ_amax_gpu,
            int(GraphBwdUid.dK_amax): dK_amax_gpu,
            int(GraphBwdUid.dV_amax): dV_amax_gpu,
        }
        if with_sink_token:
            variant_pack_bwd[int(GraphBwdUid.sink_token)] = sink_token_gpu
            variant_pack_bwd[int(GraphBwdUid.dSink_token)] = dSink_token_gpu

        # Execute backward graph
        workspace_bwd = torch.empty(graph_bwd.get_workspace_size(), dtype=torch.uint8, device="cuda")
        if perf:
            times_ms = time_execution(graph_bwd.execute, variant_pack_bwd, workspace_bwd, cudnn_handle)
            print(f"@@@@ MXFP8 Bwd graph_bwd.execute avg_time_ms={times_ms.mean().item():.3f}")
            profile_execution(graph_bwd.execute, variant_pack_bwd, workspace_bwd, cudnn_handle)
        torch.cuda.synchronize()
        graph_bwd.execute(variant_pack_bwd, workspace_bwd, handle=cudnn_handle)
        torch.cuda.synchronize()

        # Determinism check
        dQ_gpu_rerun = dQ_gpu.clone().detach()
        dK_gpu_rerun = dK_gpu.clone().detach()
        dV_gpu_rerun = dV_gpu.clone().detach()
        dQ_amax_gpu_rerun = dQ_amax_gpu.clone().detach()
        dK_amax_gpu_rerun = dK_amax_gpu.clone().detach()
        dV_amax_gpu_rerun = dV_amax_gpu.clone().detach()

        torch.fill_(dQ_gpu, float("nan"))
        torch.fill_(dK_gpu, float("nan"))
        torch.fill_(dV_gpu, float("nan"))
        torch.fill_(dQ_amax_gpu, float("nan"))
        torch.fill_(dK_amax_gpu, float("nan"))
        torch.fill_(dV_amax_gpu, float("nan"))
        torch.cuda.synchronize()
        graph_bwd.execute(variant_pack_bwd, workspace_bwd, handle=cudnn_handle)
        torch.cuda.synchronize()

        # exact_equal permits matching NaNs, which cannot validate an amax output.
        for name, actual, previous in (
            ("dQ", dQ_amax_gpu, dQ_amax_gpu_rerun),
            ("dK", dK_amax_gpu, dK_amax_gpu_rerun),
            ("dV", dV_amax_gpu, dV_amax_gpu_rerun),
        ):
            assert torch.isfinite(actual).all() and torch.isfinite(previous).all(), f"{name} amax must be finite on both executions"

        determin_err_count = 0
        determin_err_count += exact_equal(dQ_gpu, dQ_gpu_rerun, tag="dQ_determin", disp_elems=request.config.getoption("--diffs"))
        determin_err_count += exact_equal(dK_gpu, dK_gpu_rerun, tag="dK_determin", disp_elems=request.config.getoption("--diffs"))
        determin_err_count += exact_equal(dV_gpu, dV_gpu_rerun, tag="dV_determin", disp_elems=request.config.getoption("--diffs"))
        determin_err_count += exact_equal(dQ_amax_gpu, dQ_amax_gpu_rerun, tag="dQ_amax_determin", disp_elems=request.config.getoption("--diffs"))
        determin_err_count += exact_equal(dK_amax_gpu, dK_amax_gpu_rerun, tag="dK_amax_determin", disp_elems=request.config.getoption("--diffs"))
        determin_err_count += exact_equal(dV_amax_gpu, dV_amax_gpu_rerun, tag="dV_amax_determin", disp_elems=request.config.getoption("--diffs"))

        if determin_err_count != 0:
            print("@@@@ Overall result: FAILED, determinism check failed - outputs differ between runs.")
            pytest.fail("determinism check failed", pytrace=False)


        if not perf:
            def reference_backward(**exact):
                return compute_ref_backward(
                    q_fp8_d, q_fp8_s, k_fp8_d, k_fp8_s, v_fp8_d,
                    o_f16, dO_f16, dO_fp8_d, dO_fp8_s,
                    attn_scale_ref,
                    sf_q_d_ref, sf_q_s_ref, sf_k_d_ref, sf_k_s_ref, sf_v_d_ref,
                    sf_dO_d_ref, sf_dO_s_ref,
                    torch_itype=torch_itype, torch_otype=torch_otype,
                    left_bound=left_bound, right_bound=right_bound, diag_align=diag_align,
                    sink_token=sink_token_gpu,
                    # stats_bwd is what the backward graph is fed, so use it here too.
                    stats=stats_bwd, **exact,
                )

            dQ_ref, dK_ref, dV_ref, dSink_token_ref = reference_backward()
            exact_refs = reference_backward(quantize_ds=False, quantize_p=False)[:3]

            for actual, expected, exact, name, keys in (
                (dQ_gpu, dQ_ref, exact_refs[0], "dQ", s_kv),
                (dK_gpu, dK_ref, exact_refs[1], "dK", s_qo),
                (dV_gpu, dV_ref, exact_refs[2], "dV", s_qo),
            ):
                # dV carries the largest magnitudes, so it needs one wider step than fp8.  The kernel and
                # the reference round P and dS to E4M3 independently; a value on a code midpoint moves the
                # d-row it feeds by one code step times the operand (assert_close_fp8_grad), e.g. one dS
                # flip against a constant |Q| = 16 column shifted a whole dK row by 0.25 on SM103
                # (bprop.mxfp8.dense test236).
                assert_lp_grad(actual, expected, exact, 0.125, 0.20, tag=name, keys=keys, element_cap=4 * 0.125)

            if with_sink_token and dSink_token_ref is not None:
                dSink_err = compare_tensors(dSink_token_gpu, dSink_token_ref, 0.08, 0.20, "dSink_token")
                assert dSink_err == 0, f"dSink_token mismatch: {dSink_err} elements differ"

            for actual, expected, name in (
                (dQ_gpu, dQ_ref, "dQ"),
                (dK_gpu, dK_ref, "dK"),
                (dV_gpu, dV_ref, "dV"),
            ):
                assert compare_amax(actual, expected, rtol=0.04, tag=name), f"{name} amax mismatch: 1 element differs"
