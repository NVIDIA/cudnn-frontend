# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cudnn
import math
import re
from typing import Callable, NamedTuple
import pytest
import torch
from enum import IntEnum
from looseversion import LooseVersion

from .fp16_ref import compute_ref, compute_ref_backward
from .random_config import mhas_random_fraction, packed_token_capacity
from .mhas_fuzz import execute_forward, with_rebind
from .softmax_knobs import LN2, prefold_factor
from .helpers import (
    convert_to_cudnn_type,
    exact_equal,
    approx_equal,
    alloc_tensor,
    prefix_sum,
    convert_packed_to_uniform,
    convert_uniform_to_packed,
    ragged_live_rows,
    create_container_and_page_table,
    inject_negative_score_rows,
    time_execution,
    time_execution_cupti,
    profile_execution,
    print_tensor_stats,
    note_frost_routing,
)

# fmt: off

class TensorUid(IntEnum):
    q = 0
    k = 1
    v = 2
    o = 3
    stats = 4
    bias = 5
    dQ = 6
    dK = 7
    dV = 8
    dO = 9
    dBias = 10
    seq_len_q = 11
    seq_len_kv = 12
    q_ragged_offset = 13
    k_ragged_offset = 14
    v_ragged_offset = 15
    o_ragged_offset = 16
    stats_ragged_offset = 17  # Also used for score_max and score_sum_exp
    seed = 18
    offset = 19
    rng_dump = 20
    block_mask = 21
    container_k = 22
    container_v = 23
    page_table_k = 24
    page_table_v = 25
    workspace = 26
    score_max = 27
    score_sum_exp = 28
    sink_token = 29
    dSink_token = 30
    rope_freqs = 31
    q_rot = 32
    k_rot = 33
    dQ_rot = 34
    dK_rot = 35
    cu_seq_len_q = 36
    cu_seq_len_kv = 37
    attn_scale = 38

def validate_config(cfg):
    if not all((x > 0 and type(x) == int) for x in (cfg.batches, cfg.d_qk, cfg.d_v, cfg.s_q, cfg.s_kv, cfg.h_q, cfg.h_k, cfg.h_v)):
       assert False, "tensor dimensions must be integer and positive"

    assert cfg.shape_q == (cfg.batches, cfg.h_q, cfg.s_q, cfg.d_qk), f"wrong shape_q={cfg.shape_q}"
    assert cfg.shape_k == (cfg.batches, cfg.h_k, cfg.s_kv, cfg.d_qk), f"wrong shape_k={cfg.shape_k}"
    assert cfg.shape_v == (cfg.batches, cfg.h_v, cfg.s_kv, cfg.d_v), f"wrong shape_v={cfg.shape_v}"
    assert cfg.shape_o == (cfg.batches, cfg.h_q, cfg.s_q, cfg.d_v), f"wrong shape_o={cfg.shape_o}"
    assert cfg.shape_stats == (cfg.batches, cfg.h_q, cfg.s_q, 1), f"wrong shape_stats={cfg.shape_stats}"

    if cfg.is_train:
        assert cfg.is_paged == False and cfg.block_size == None, "paged attention not allowed in backward pass"

    if cfg.is_ragged:
        assert cfg.is_padding == True, "is_ragged=True and is_padding=False not allowed"

    if cfg.is_cu_seq_len:
        assert cfg.is_padding == True, "is_cu_seq_len=True requires is_padding=True"
        # cu_seq_len_q / cu_seq_len_kv reach the backward graph too (unified backward, cuDNN 9.29+); the composite
        # backward waives them through the support surface.
        assert cfg.cu_seq_len_sides in ("both", "q", "kv"), f"invalid cu_seq_len_sides={cfg.cu_seq_len_sides}"

    assert isinstance(cfg.seq_len_q, (list, tuple)), "input 'seq_len_q' must be list or tuple"
    if cfg.is_padding:
        assert len(cfg.seq_len_q) == cfg.batches, f"wrong 'seq_len_q' length"
    else:
        assert len(cfg.seq_len_q) == 0, f"wrong 'seq_len_q' length, expecting 0"

    assert isinstance(cfg.seq_len_kv, (list, tuple)), "input 'seq_len_kv' must be list or tuple"
    if cfg.is_padding:
        assert len(cfg.seq_len_kv) == cfg.batches, f"wrong 'seq_len_kv' length, expecting {cfg.batches}"
    else:
        assert len(cfg.seq_len_kv) == 0, f"wrong 'seq_len_kv' length, expecting 0"

    assert all(x >= 0 and type(x) == int for x in cfg.seq_len_q), f"wrong seq_len_q={cfg.seq_len_q}"
    assert all(x >= 0 and type(x) == int for x in cfg.seq_len_kv), f"wrong seq_len_kv={cfg.seq_len_kv}"

    cudnn_version = LooseVersion(cudnn.backend_version_string())
    if cudnn_version < "9.10.0":
        print("@@@@ Overall result: WAIVED, test_mhas_v2.py supports cudnn 9.10.0 or higher.")
        pytest.skip("test_mhas_v2.py requires cudnn 9.10.0 or higher")

    if cudnn_version < "9.13.1" and cfg.implementation == cudnn.attention_implementation.UNIFIED:
        print("@@@@ Overall result: WAIVED, unified SDPA implementation requires cudnn 9.13.1 or higher.")
        pytest.skip("unified SDPA implementation requires cudnn 9.13.1 or higher")

    if cudnn_version < "9.29.0" and cfg.is_train and cfg.implementation == cudnn.attention_implementation.UNIFIED:
        print("@@@@ Overall result: WAIVED, unified SDPA backward implementation requires cudnn 9.29.0 or higher.")
        pytest.skip("unified SDPA backward implementation requires cudnn 9.29.0 or higher")

    if cfg.s_q == cfg.s_kv == 1:
        print("@@@@ Overall result: WAIVED, skipping known issue of s_q == s_kv == 1.")
        pytest.skip("skipping known issue of s_q == s_kv == 1")

    if cudnn_version < "9.20.0" and (cfg.is_train, cfg.with_score_max, cfg.with_score_sum_exp) not in \
        [(False, False, False), (True, False, False), (False, True, True)]:
        print("@@@@ Overall result: WAIVED, certain combinations of softmax outputs require cuDNN 9.20.0 or higher.")
        pytest.skip("certain combinations of softmax outputs require cuDNN 9.20.0 or higher")

    if cudnn_version < "9.24.0" and cfg.is_cu_seq_len:
        print("@@@@ Overall result: WAIVED, cu_seq_len_q/cu_seq_len_kv require cuDNN 9.24.0 or higher.")
        pytest.skip("cu_seq_len_q/cu_seq_len_kv require cuDNN 9.24.0 or higher")

    if cudnn_version < "9.25.0" and cfg.is_cu_seq_len and cfg.cu_seq_len_sides != "both":
        print("@@@@ Overall result: WAIVED, mixed-form sequence lengths require cuDNN 9.25.0 or higher.")
        pytest.skip("mixed-form sequence lengths (cumulative on one side only) require cuDNN 9.25.0 or higher")

    # Forward empty-sequence handling is qualified on 9.24 with FE's backend
    # guards. Keep the training qualification floor separate; a forward guard
    # does not establish backward support. These are test floors, not the
    # versions where the underlying backend defects were introduced.
    zero_seqlen_floor = "9.25.0" if cfg.is_train else "9.24.0"
    if cudnn_version < zero_seqlen_floor and (0 in cfg.seq_len_q or 0 in cfg.seq_len_kv):
        print(f"@@@@ Overall result: WAIVED, zero sequence length SDPA requires cuDNN {zero_seqlen_floor} or higher.")
        pytest.skip(f"zero sequence length SDPA requires cuDNN {zero_seqlen_floor} or higher")


def kv_packed(cfg) -> bool:
    """Whether K/V are PACKED (ragged) buffers: a ragged config over dense K/V.
    Ragged Q over PAGED K/V keeps K/V dense -- the page pools are carved from the
    padded (B, H, S, D) tensors and only Q / O / Stats carry ragged offsets
    (FlashInfer's prefill-style paged graph; cuDNN's paged contract)."""
    return bool(cfg.is_ragged and not cfg.is_paged)


# This file's fixed attention scale: inject_negative_score_rows sizes its rows against it (before
# any fold), and the backward always consumes it.
ATTN_SCALE = 0.125


def fwd_stats(cfg) -> bool:
    """Whether the FORWARD graph produces Stats: always with the backward (it consumes them), else on
    an explicit ``cfg.fwd_stats=True`` (an inference sweep drawing the Stats kernel specialization)."""
    return bool(cfg.is_train or getattr(cfg, "fwd_stats", None) is True)


def softmax_scales(cfg):
    """``(forward-graph attn_scale, reference / backward attn_scale)``.  Under
    ``cfg.attn_scale_prefolded`` the allocated Q already carries ``ATTN_SCALE * log2(e)``
    (allocate_tensors), so the forward op gets ``attn_scale=None`` (plus the
    ``attn_scale_prefolded=True`` attribute) and the reference -- and a backward, which consumes
    that same folded Q -- evaluate the softmax with ``ln 2``: softmax(ln2 * S_folded) = 2^S_folded,
    the attention the kernel's pre-folded arm computes."""
    if getattr(cfg, "attn_scale_prefolded", False):
        return None, LN2
    scale = ATTN_SCALE if getattr(cfg, "attn_scale_value", None) is None else float(cfg.attn_scale_value)
    return scale, scale


def graph_attn_scale(cfg, graph, scale):
    """The attn_scale argument of the sdpa op: the constant, or under ``cfg.runtime_attn_scale`` a pass-by-value
    tensor (TE's declaration) whose value create_*_graph binds in the variant pack."""
    if scale is None or not getattr(cfg, "runtime_attn_scale", False):
        return scale
    return graph.tensor(uid=int(TensorUid.attn_scale), dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)


def _bind_attn_scale(cfg, variant_pack, scale):
    if scale is not None and getattr(cfg, "runtime_attn_scale", False):
        variant_pack[int(TensorUid.attn_scale)] = torch.tensor([scale], dtype=torch.float32)


def declared_totals(cfg, max_t_q, max_t_kv):
    """max_total_seq_len_q/kv as declared: the buffer capacity plus ``cfg.declared_token_slack`` (TE's bucket)."""
    slack = getattr(cfg, "declared_token_slack", 0) or 0
    return max_t_q + slack, max_t_kv + slack


def _lever_kwargs(cfg):
    """The cc 10.7 softmax levers as graph.sdpa kwargs (sdpa/softmax_knobs.py).  Python-only op
    attributes are passed only when SET: a SET attribute makes the node backend-unlowerable."""
    kwargs = {}
    if getattr(cfg, "softmax_precision", None) is not None:
        kwargs["softmax_precision"] = cfg.softmax_precision
    if getattr(cfg, "attn_scale_prefolded", False):
        kwargs["attn_scale_prefolded"] = True
    return kwargs


def _fold_attn_scale_into_q(cfg, q):
    """The pre-folded contract: Q carries ATTN_SCALE * log2(e), rounded ONCE in Q's dtype (the
    reference consumes this same rounded Q with attn_scale = ln 2).  After inject_negative_score_rows,
    which sizes its rows against the unfolded scale."""
    if getattr(cfg, "attn_scale_prefolded", False):
        q.mul_(prefold_factor(ATTN_SCALE))


def _first_visible_keys(cfg):
    """Per batch, the first key any query row sees under the left window (the reference's mask: row r sees key c
    when c - r > offset - left_bound, offset = S_kv - S_q under BOTTOM_RIGHT, else 0)."""
    lens_q = cfg.seq_len_q if cfg.is_padding else [cfg.s_q] * cfg.batches
    lens_kv = cfg.seq_len_kv if cfg.is_padding else [cfg.s_kv] * cfg.batches
    bottom_right = cfg.diag_align == cudnn.diagonal_alignment.BOTTOM_RIGHT
    return [max(0, ((n_kv - n_q) if bottom_right else 0) - cfg.left_bound + 1) if n_q else 0 for n_q, n_kv in zip(lens_q, lens_kv)]


def _packed_capacities(cfg):
    # total_q/total_kv are first-class capacities: honor explicit (possibly
    # slack-fuzzed) totals, falling back to the minimal packed capacity.
    max_t_q = (cfg.total_q or packed_token_capacity(cfg.seq_len_q)) if cfg.is_ragged else None
    max_t_kv = (cfg.total_kv or packed_token_capacity(cfg.seq_len_kv)) if cfg.is_ragged else None
    return max_t_q, max_t_kv


def allocate_tensors(cfg, rng_data_gen, perf=False):
    allocs = {}
    origins = cfg.ragged_origin_rows or {}
    max_t_q, max_t_kv = _packed_capacities(cfg)

    # When perf mode is enabled, use normal distribution instead of sparse small integers
    # to avoid artificially fast timings from GPU memory compression of sparse data.
    si = not perf

    if cfg.is_ragged:
        # 3-D (token, head, elem) strides come from the 4-D configs, so
        # per-tensor token-stride gaps (with_ragged_token_gap) reach the
        # actual buffers.
        q_strides = (cfg.stride_q[2], cfg.stride_q[1], cfg.stride_q[3])
        k_strides = (cfg.stride_k[2], cfg.stride_k[1], cfg.stride_k[3])
        v_strides = (cfg.stride_v[2], cfg.stride_v[1], cfg.stride_v[3])
        o_strides = (cfg.stride_o[2], cfg.stride_o[1], cfg.stride_o[3])
        allocs[TensorUid.q] = alloc_tensor((max_t_q, cfg.h_q, cfg.d_qk), cfg.data_type, strides=q_strides, rng=rng_data_gen, mean=-0.5, std=1.0, sparse_int=si)
        if kv_packed(cfg):
            allocs[TensorUid.k] = alloc_tensor((max_t_kv, cfg.h_k, cfg.d_qk), cfg.data_type, strides=k_strides, rng=rng_data_gen, mean=-0.5, std=1.0, sparse_int=si)
            allocs[TensorUid.v] = alloc_tensor((max_t_kv, cfg.h_v, cfg.d_v), cfg.data_type, strides=v_strides, rng=rng_data_gen, mean=-0.5, std=1.0, sparse_int=si)
        else:
            # Ragged Q over PAGED K/V (FlashInfer's prefill-style paged graph): the
            # K/V side is the dense padded (B, H, S, D) tensors the page pools are
            # carved from -- only Q / O / Stats are packed.
            allocs[TensorUid.k] = alloc_tensor(cfg.shape_k, cfg.data_type, strides=cfg.stride_k, rng=rng_data_gen, mean=-0.5, std=1.0, sparse_int=si)
            allocs[TensorUid.v] = alloc_tensor(cfg.shape_v, cfg.data_type, strides=cfg.stride_v, rng=rng_data_gen, mean=-0.5, std=1.0, sparse_int=si)
        if not perf:
            # keep at least a few q rows in the deeply-negative-score regime
            # (see inject_negative_score_rows); 0.125 matches this file's attn_scale.
            # slice to the valid packed prefixes: max_t_* is rounded-up capacity,
            # so sampling the full buffer could land only on ignored padding rows
            k_live = allocs[TensorUid.k][0][: sum(cfg.seq_len_kv)] if kv_packed(cfg) else allocs[TensorUid.k][0]
            inject_negative_score_rows(allocs[TensorUid.q][0][: sum(cfg.seq_len_q)], k_live, rng_data_gen, attn_scale=ATTN_SCALE)
        _fold_attn_scale_into_q(cfg, allocs[TensorUid.q][0])
        allocs[TensorUid.o] = alloc_tensor((max_t_q, cfg.h_q, cfg.d_v), cfg.data_type, strides=o_strides)
        # cfg.stride_stats is 4-D (b, h, s, 1); its [1] and [2] entries are the head and token
        # strides of the packed buffer, which is exactly the (h, s) part of the 3-D alloc below.
        stats_strides = (cfg.stride_stats[2], cfg.stride_stats[1], 1)
        allocs[TensorUid.stats] = alloc_tensor((max_t_q, cfg.h_q, 1), torch.float32, strides=stats_strides) if fwd_stats(cfg) else (None, None, None)
        allocs[TensorUid.score_max] = alloc_tensor((max_t_q, cfg.h_q, 1), torch.float32, strides=stats_strides) if cfg.with_score_max else (None, None, None)
        allocs[TensorUid.score_sum_exp] = alloc_tensor((max_t_q, cfg.h_q, 1), torch.float32, strides=stats_strides) if cfg.with_score_sum_exp else (None, None, None)
        if cfg.is_train:
            allocs[TensorUid.dQ] = alloc_tensor((max_t_q, cfg.h_q, cfg.d_qk), cfg.data_type, strides=q_strides)
            allocs[TensorUid.dK] = alloc_tensor((max_t_kv, cfg.h_k, cfg.d_qk), cfg.data_type, strides=k_strides)
            allocs[TensorUid.dV] = alloc_tensor((max_t_kv, cfg.h_v, cfg.d_v), cfg.data_type, strides=v_strides)
            allocs[TensorUid.dO] = alloc_tensor((max_t_q, cfg.h_q, cfg.d_v), cfg.data_type, strides=o_strides, rng=rng_data_gen, mean=0.0, std=0.1, sparse_int=si)
        # NaN-poison the capacity tail (tokens past the last ragged offset).
        # No engine may ever read those rows; finite random data there hides
        # capacity-vs-live-token binding bugs because the padding mask turns
        # them into exact zeros (0 x finite = 0), while real recycled device
        # memory holds NaN bit patterns (0 x NaN = NaN) — GitHub issue #624.
        # This makes f16/bf16 consistent with the fp8 harness, whose
        # convert_uniform_to_packed always NaN-fills the tail.
        total_t_q, total_t_kv = sum(cfg.seq_len_q), sum(cfg.seq_len_kv)
        packed_tails = ((TensorUid.q, total_t_q),) + (((TensorUid.k, total_t_kv), (TensorUid.v, total_t_kv)) if kv_packed(cfg) else ())
        for uid, total in packed_tails:
            allocs[uid][0][total:] = float("nan")
        if cfg.is_train:
            allocs[TensorUid.dO][0][total_t_q:] = float("nan")
        # Preserve the originally generated logical payload, then place it at
        # each port's independent physical rows. Interior holes stay poisoned.
        for name in ("q", "k", "v", "dO"):
            port = "o" if name == "dO" else name
            if port not in origins or (name == "dO" and not cfg.is_train) or (name in ("k", "v") and not kv_packed(cfg)):
                continue
            lengths = cfg.seq_len_kv if name in ("k", "v") else cfg.seq_len_q
            tensor = allocs[getattr(TensorUid, name)][0]
            payload = tensor[:sum(lengths)].clone()
            tensor.fill_(float("nan"))
            compact = 0
            for start, length in zip(origins[port], lengths):
                tensor[start:start + length].copy_(payload[compact:compact + length])
                compact += length
    else:
        allocs[TensorUid.q] = alloc_tensor(cfg.shape_q, cfg.data_type, strides=cfg.stride_q, rng=rng_data_gen, mean=-0.5, std=1.0, sparse_int=si)
        allocs[TensorUid.k] = alloc_tensor(cfg.shape_k, cfg.data_type, strides=cfg.stride_k, rng=rng_data_gen, mean=-0.5, std=1.0, sparse_int=si)
        allocs[TensorUid.v] = alloc_tensor(cfg.shape_v, cfg.data_type, strides=cfg.stride_v, rng=rng_data_gen, mean=-0.5, std=1.0, sparse_int=si)
        if not perf:
            inject_negative_score_rows(allocs[TensorUid.q][0], allocs[TensorUid.k][0], rng_data_gen, attn_scale=ATTN_SCALE)
        _fold_attn_scale_into_q(cfg, allocs[TensorUid.q][0])
        allocs[TensorUid.o] = alloc_tensor(cfg.shape_o, cfg.data_type, strides=cfg.stride_o)
        allocs[TensorUid.stats] = alloc_tensor(cfg.shape_stats, torch.float32, strides=cfg.stride_stats) if fwd_stats(cfg) else (None, None, None)
        allocs[TensorUid.score_max] = alloc_tensor(cfg.shape_stats, torch.float32, strides=cfg.stride_stats) if cfg.with_score_max else (None, None, None)
        allocs[TensorUid.score_sum_exp] = alloc_tensor(cfg.shape_stats, torch.float32, strides=cfg.stride_stats) if cfg.with_score_sum_exp else (None, None, None)
        if cfg.is_train:
            allocs[TensorUid.dQ] = alloc_tensor(cfg.shape_q, cfg.data_type, strides=cfg.stride_q)
            allocs[TensorUid.dK] = alloc_tensor(cfg.shape_k, cfg.data_type, strides=cfg.stride_k)
            allocs[TensorUid.dV] = alloc_tensor(cfg.shape_v, cfg.data_type, strides=cfg.stride_v)
            allocs[TensorUid.dO] = alloc_tensor(cfg.shape_o, cfg.data_type, strides=cfg.stride_o, rng=rng_data_gen, mean=0.0, std=0.1, sparse_int=si)

    seq_len_q_gpu = torch.tensor(cfg.seq_len_q, dtype=torch.int32, device="cuda").view(-1) if len(cfg.seq_len_q) > 0 else None
    seq_len_kv_gpu = torch.tensor(cfg.seq_len_kv, dtype=torch.int32, device="cuda").view(-1) if len(cfg.seq_len_kv) > 0 else None

    # A side using the cumulative form gets a 1-D (b+1,) int32 prefix-sum of its
    # per-batch seq_lens (the frontend promotes these to the 4-D form the backend
    # requires) instead of the regular per-batch tensor. The two sides choose
    # independently (cu_seq_len_sides), so mixed forms are exercised too.
    if cfg.is_cu_seq_len_q():
        allocs[TensorUid.cu_seq_len_q] = (prefix_sum(seq_len_q_gpu).to(torch.int32).view(-1), None, None)
    else:
        allocs[TensorUid.seq_len_q] = (seq_len_q_gpu, None, None)
    if cfg.is_cu_seq_len_kv():
        allocs[TensorUid.cu_seq_len_kv] = (prefix_sum(seq_len_kv_gpu).to(torch.int32).view(-1), None, None)
    else:
        allocs[TensorUid.seq_len_kv] = (seq_len_kv_gpu, None, None)

    if cfg.is_ragged:
        # When testing the ragged offset multiplier, store the offsets in coarser
        # units by dividing out a per-tensor multiplier (M_q=M_k=d_qk, M_v=M_o=d_v);
        # the engine recovers the true element offset by multiplying back. stats keeps
        # the default multiplier of 1. The chosen multipliers always divide evenly.
        q_off_mult = cfg.d_qk if cfg.with_ragged_offset_multiplier else 1
        k_off_mult = cfg.d_qk if cfg.with_ragged_offset_multiplier else 1
        v_off_mult = cfg.d_v if cfg.with_ragged_offset_multiplier else 1
        o_off_mult = cfg.d_v if cfg.with_ragged_offset_multiplier else 1
        # Offsets scale by each tensor's ACTUAL token stride (stride[2]), not an
        # assumed-packed h*d — K/V may carry a token-stride gap (kv-interleaved).
        allocs[TensorUid.q_ragged_offset] = (((torch.tensor(origins["q"], device="cuda", dtype=torch.int64) if "q" in origins else prefix_sum(seq_len_q_gpu)) * cfg.stride_q[2] // q_off_mult).to(torch.int64), None, None)
        if kv_packed(cfg):
            allocs[TensorUid.k_ragged_offset] = (((torch.tensor(origins["k"], device="cuda", dtype=torch.int64) if "k" in origins else prefix_sum(seq_len_kv_gpu)) * cfg.stride_k[2] // k_off_mult).to(torch.int64), None, None)
            allocs[TensorUid.v_ragged_offset] = (((torch.tensor(origins["v"], device="cuda", dtype=torch.int64) if "v" in origins else prefix_sum(seq_len_kv_gpu)) * cfg.stride_v[2] // v_off_mult).to(torch.int64), None, None)
        allocs[TensorUid.o_ragged_offset] = (((torch.tensor(origins["o"], device="cuda", dtype=torch.int64) if "o" in origins else prefix_sum(seq_len_q_gpu)) * cfg.stride_o[2] // o_off_mult).to(torch.int64), None, None)
        # Stats offsets are in elements and scale by its token stride: h_q for token-major stats,
        # 1 for head-major.
        allocs[TensorUid.stats_ragged_offset] = (((torch.tensor(origins["stats"], device="cuda", dtype=torch.int64) if "stats" in origins else prefix_sum(seq_len_q_gpu)) * cfg.stride_stats[2]).to(torch.int64), None, None)

    if cfg.is_bias:
        allocs[TensorUid.bias] = alloc_tensor((1, cfg.h_q, cfg.s_q, cfg.s_kv), cfg.data_type, rng=rng_data_gen, mean=0.0, std=1.0, sparse_int=si)
    if cfg.is_train and cfg.is_bias:
        allocs[TensorUid.dBias] = alloc_tensor((1, cfg.h_q, cfg.s_q, cfg.s_kv), cfg.data_type)

    if cfg.is_block_mask:
        TILE_M, TILE_N = 128, 128
        block_mask_gpu = torch.randint(0, 256, (cfg.batches, cfg.h_q, (cfg.s_q + TILE_M - 1) // TILE_M, ((cfg.s_kv + TILE_N - 1) // TILE_N + 7) // 8), dtype=torch.uint8, device="cuda", generator=rng_data_gen)
        allocs[TensorUid.block_mask] = (block_mask_gpu, None, None)

    if cfg.is_dropout:
        allocs[TensorUid.seed] = (torch.full((1, 1, 1, 1), 123456, dtype=torch.int64, device="cuda"), None, None)
        allocs[TensorUid.offset] = (torch.full((1, 1, 1, 1), 789, dtype=torch.int64, device="cuda"), None, None)
        allocs[TensorUid.rng_dump] = (torch.zeros((cfg.batches, cfg.h_q, cfg.s_q, cfg.s_kv), dtype=torch.float32, device="cuda"), None, None)
    if cfg.with_sink_token:
        allocs[TensorUid.sink_token] = alloc_tensor((1, cfg.h_q, 1, 1), torch.float32, rng=rng_data_gen, mean=0.0, std=0.5, sparse_int=si)
        if getattr(cfg, "sink_token_value", None) is not None:
            # One fixed sink logit on every head (ExecConfig.sink_token_value): the keyless-row pins at the far
            # ends of the sink fold.  The reference reads this same tensor (compute_and_compare_reference).
            allocs[TensorUid.sink_token][0].fill_(float(cfg.sink_token_value))
    if cfg.is_train and cfg.with_sink_token:
        allocs[TensorUid.dSink_token] = alloc_tensor((1, cfg.h_q, 1, 1), torch.float32)

    if cfg.is_paged:
        # Dead-page poison (ExecConfig.paged_nan_dead_pages, a FROST-route promise) needs the per-batch KV
        # lengths; the pool layout (HND, or the token-major NHD pools) is declared through the container's
        # strides at graph build.  The reference reads the dense K/V, so neither changes it.
        poison = cfg.seq_len_kv if (getattr(cfg, "paged_nan_dead_pages", False) and cfg.is_padding) else None
        pool_layout = getattr(cfg, "paged_pool_layout", None) or "hnd"
        first = _first_visible_keys(cfg) if getattr(cfg, "paged_nan_before_window", False) else None
        tail = cfg.seq_len_kv if getattr(cfg, "paged_nan_tail_rows", False) else None
        container_k, page_table_k = create_container_and_page_table(allocs[TensorUid.k][0], cfg.block_size, seq_lens=poison, layout=pool_layout, first_keys=first, tail_lens=tail)
        container_v, page_table_v = create_container_and_page_table(allocs[TensorUid.v][0], cfg.block_size, seq_lens=poison, layout=pool_layout, first_keys=first, tail_lens=tail)
        allocs[TensorUid.container_k] = (container_k, None, None)
        allocs[TensorUid.container_v] = (container_v, None, None)
        allocs[TensorUid.page_table_k] = (page_table_k, None, None)
        allocs[TensorUid.page_table_v] = (page_table_v, None, None)

    # RoPE: allocate freqs + the rotated Q/K outputs (now user-bound real tensors,
    # not virtual workspace). Q_rot and K_rot share dims/strides with Q and K.
    if getattr(cfg, 'with_rope', False) and not cfg.is_ragged:
        d2 = cfg.d_qk // 2
        theta = 10000.0
        dim_idx = torch.arange(d2, device="cuda").float()
        freqs_1d = 1.0 / (theta ** (dim_idx / d2))
        max_s = max(cfg.s_q, cfg.s_kv)
        pos = torch.arange(max_s, device="cuda").float()
        angles = torch.outer(pos, freqs_1d)  # [max_s, d2]
        freqs_gpu = torch.zeros(max_s, 1, 1, cfg.d_qk, device="cuda")
        freqs_gpu[:, 0, 0, :d2] = angles
        allocs[TensorUid.rope_freqs] = (freqs_gpu, None, None)
        allocs[TensorUid.q_rot] = alloc_tensor(cfg.shape_q, cfg.data_type, strides=cfg.stride_q)
        allocs[TensorUid.k_rot] = alloc_tensor(cfg.shape_k, cfg.data_type, strides=cfg.stride_k)
        if cfg.is_train:
            allocs[TensorUid.dQ_rot] = alloc_tensor(cfg.shape_q, cfg.data_type, strides=cfg.stride_q)
            allocs[TensorUid.dK_rot] = alloc_tensor(cfg.shape_k, cfg.data_type, strides=cfg.stride_k)

    tensors = {uid: alloc[0] for uid, alloc in allocs.items()}
    return allocs, tensors, max_t_q, max_t_kv


def _sm107_half_plan_record(graph, overrides):
    """Translate a historical test-line pin to one explicit implementation record.

    The production selector determines the owner before create_execution_plan;
    the execution API still rejects retired records rather than translating them.
    """
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs
    from cudnn.sdpa.fwd.heuristics import select_sm107_d512_geometry, select_sm107_half_geometry
    from cudnn.sdpa.graph_analyzer import analyze
    from sdpa.frost.frost_test_utils import half_engine_names

    names = half_engine_names("sm107")
    base = {}
    for i in range(graph.get_execution_plan_count()):
        if graph.get_plan_name_at_index(i).split("[", 1)[0] in names:
            _, base = graph.get_engine_and_knobs_at_index(i)
            break
    facts = analyze(graph)
    requested = SdpaFwdKnobs.from_public({**base, **overrides})
    selector = select_sm107_d512_geometry if facts.d_qk in (512, 576) else select_sm107_half_geometry
    geometry = selector(facts, requested)
    family = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd")
    return family.offered_ids()[geometry.implementation], geometry.canonical_knobs(requested).to_public()


def _apply_plan_pin(graph, cfg, fuzz=True):
    """``cfg.plan_pin`` (ExecConfig): select the first backend plan, entry ``index`` of the heuristic list, or append
    ONE explicit FROST knob set through graph.create_execution_plan and select it.  select_plan is strict, so a decline
    of the pinned plan raises at check_support / build_plans instead of walking on -- the harness turns that into a
    FAIL.  Without a pin, a case that drew the random-plan axis (``cfg.fuzz_plan_seed``) selects and builds its draw."""
    pin = getattr(cfg, "plan_pin", None)
    if not pin:
        if fuzz and getattr(cfg, "fuzz_plan_seed", None):
            from .mhas_fuzz import fuzz_plan

            fuzz_plan(graph, cfg, lambda g, c: _apply_plan_pin(g, c, fuzz=False))
        return
    if "index" in pin:
        name = graph.get_plan_name_at_index(pin["index"])
        if name != pin["name"]:
            pytest.fail(f"plan_pin index {pin['index']} is {name!r} here, the pin recorded {pin['name']!r}", pytrace=False)
        graph.select_plan(pin["index"])
        print(f"@@@@ plan pin: {name}")
        return
    from cudnn.engines.engine_ids import is_backend_engine

    pairs = []  # (index, engine_id, {knob_type: int}); the backend's delegating entry (OPENSOURCE) has no replayable pair
    for i in range(graph.get_execution_plan_count()):
        try:
            engine_id, knobs = graph.get_engine_and_knobs_at_index(i)
        except NotImplementedError:
            continue
        pairs.append((i, engine_id, knobs))
    if pin["engine"] == "backend":
        index = next((i for i, eid, _ in pairs if is_backend_engine(eid)), None)
        if index is None:
            names = [graph.get_plan_name_at_index(i) for i in range(graph.get_execution_plan_count())]
            pytest.fail(f"plan_pin backend: the unified list holds no backend plan for this graph (the backend declined it); plans: {names}", pytrace=False)
        graph.select_plan(index)
        return
    from cudnn.engines.manifest import MANIFEST

    family = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd")
    engine_id = family.offered_ids().get(pin["engine"])
    if engine_id is None:
        raise ValueError(f"FROST engine {pin['engine']!r} is not offered here (an opt-in row needs CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1)")
    # "exact": the pin is the whole knob set (a random-plan draw); otherwise it overrides the engine's heuristic knobs.
    base = {} if pin.get("exact") else next((knobs for _, eid, knobs in pairs if eid == engine_id), {})
    knobs = {**base, **{getattr(cudnn.knob_type, name): int(value) for name, value in (pin.get("knobs") or {}).items()}}
    if pin["engine"] == "sdpa_fwd_prefill_sm107" and (cfg.d_qk, cfg.d_v) in ((32, 32), (64, 64), (128, 128), (192, 128), (256, 256), (512, 512), (576, 512)):
        engine_id, knobs = _sm107_half_plan_record(graph, knobs)
    graph.create_execution_plan(engine_id, knobs)
    graph.select_plan(graph.get_execution_plan_count() - 1)
    print(f"@@@@ plan pin: {graph.get_plan_name_at_index(graph.get_execution_plan_count() - 1)}")


def create_forward_graph(cfg, tensors, cudnn_handle, plan=True, plan_hook=None):
    """Declare the forward graph and its variant pack.  ``plan=True`` (the default) also validates, plans
    (heur A + FALLBACK, then ``cfg.plan_pin``), checks support and builds, turning a decline into the
    harness's WAIVED skip; ``plan=False`` returns the declared, un-planned graph for a caller that plans
    itself (a decline cell asserting the typed reason).  ``plan_hook(graph)`` runs after
    ``cfg.plan_pin`` and before check_support: a test-side plan pin (graph.create_execution_plan +
    select_plan, strict) or a recorder of the offered plan list (``hook.pins = False`` keeps the
    default walk's WAIVED skip for it; a pin's decline FAILS the case)."""
    graph = _plan_forward_graph(cfg, tensors, cudnn_handle, plan, plan_hook)
    return graph, _forward_pack(cfg, tensors)


def _plan_forward_graph(cfg, tensors, cudnn_handle, plan=True, plan_hook=None):
    cudnn_dtype = convert_to_cudnn_type(cfg.data_type)
    stream = torch.cuda.current_stream().cuda_stream
    cudnn.set_stream(handle=cudnn_handle, stream=stream)
    graph = cudnn.pygraph(
        io_data_type=cudnn_dtype,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=cudnn_handle,
    )

    q = graph.tensor(uid=int(TensorUid.q), dim=cfg.shape_q, stride=cfg.stride_q, data_type=cudnn_dtype)
    k = graph.tensor(uid=int(TensorUid.k), dim=cfg.shape_k, stride=cfg.stride_k, data_type=cudnn_dtype)
    v = graph.tensor(uid=int(TensorUid.v), dim=cfg.shape_v, stride=cfg.stride_v, data_type=cudnn_dtype)

    page_table_k = page_table_v = paged_attention_max_seq_len_kv = None
    if cfg.is_paged:
        container_k_gpu = tensors.get(TensorUid.container_k)
        container_v_gpu = tensors.get(TensorUid.container_v)
        page_table_k_gpu = tensors.get(TensorUid.page_table_k)
        page_table_v_gpu = tensors.get(TensorUid.page_table_v)
        k = graph.tensor(uid=int(TensorUid.container_k), dim=container_k_gpu.size(), stride=container_k_gpu.stride(), data_type=cudnn_dtype)
        v = graph.tensor(uid=int(TensorUid.container_v), dim=container_v_gpu.size(), stride=container_v_gpu.stride(), data_type=cudnn_dtype)
        page_table_k = graph.tensor(uid=int(TensorUid.page_table_k), dim=page_table_k_gpu.size(), stride=page_table_k_gpu.stride(), data_type=cudnn.data_type.INT32)
        page_table_v = graph.tensor(uid=int(TensorUid.page_table_v), dim=page_table_v_gpu.size(), stride=page_table_v_gpu.stride(), data_type=cudnn.data_type.INT32)
        paged_attention_max_seq_len_kv = cfg.s_kv

    bias = graph.tensor(uid=int(TensorUid.bias), dim=(1, cfg.h_q, cfg.s_q, cfg.s_kv), stride=(cfg.h_q * cfg.s_q * cfg.s_kv, cfg.s_q * cfg.s_kv, cfg.s_kv, 1), data_type=cudnn_dtype) if cfg.is_bias else None

    TILE_M, TILE_N = 128, 128
    block_mask_dim = (cfg.batches, cfg.h_q, (cfg.s_q + TILE_M - 1) // TILE_M, ((cfg.s_kv + TILE_N - 1) // TILE_N + 7) // 8)
    block_mask = graph.tensor(uid=int(TensorUid.block_mask), dim=block_mask_dim, stride=(block_mask_dim[1]*block_mask_dim[2]*block_mask_dim[3], block_mask_dim[2]*block_mask_dim[3], block_mask_dim[3], 1), data_type=cudnn.data_type.UINT8) if cfg.is_block_mask else None

    seq_len_q = graph.tensor(uid=int(TensorUid.seq_len_q), dim=(cfg.batches,), stride=(1,), data_type=cudnn.data_type.INT32) if (cfg.is_padding and not cfg.is_cu_seq_len_q()) else None
    seq_len_kv = graph.tensor(uid=int(TensorUid.seq_len_kv), dim=(cfg.batches,), stride=(1,), data_type=cudnn.data_type.INT32) if (cfg.is_padding and not cfg.is_cu_seq_len_kv()) else None

    cu_seq_len_q = graph.tensor(uid=int(TensorUid.cu_seq_len_q), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT32) if cfg.is_cu_seq_len_q() else None
    cu_seq_len_kv = graph.tensor(uid=int(TensorUid.cu_seq_len_kv), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT32) if cfg.is_cu_seq_len_kv() else None

    seed = offset = dropout_tuple = rng_dump = None
    if cfg.is_dropout:
        seed = graph.tensor(uid=int(TensorUid.seed), dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64)
        offset = graph.tensor(uid=int(TensorUid.offset), dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64)
        dropout_tuple = (cfg.dropout_prob, seed, offset)
        rng_dump = graph.tensor(uid=int(TensorUid.rng_dump), dim=(cfg.batches, cfg.h_q, cfg.s_q, cfg.s_kv), stride=(cfg.h_q * cfg.s_q * cfg.s_kv, cfg.s_q * cfg.s_kv, cfg.s_kv, 1), data_type=cudnn.data_type.FLOAT)

    q_ragged_offset = graph.tensor(uid=int(TensorUid.q_ragged_offset), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT64) if cfg.is_ragged else None
    k_ragged_offset = graph.tensor(uid=int(TensorUid.k_ragged_offset), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT64) if kv_packed(cfg) else None
    v_ragged_offset = graph.tensor(uid=int(TensorUid.v_ragged_offset), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT64) if kv_packed(cfg) else None
    o_ragged_offset = graph.tensor(uid=int(TensorUid.o_ragged_offset), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT64) if cfg.is_ragged else None
    stats_ragged_offset = graph.tensor(uid=int(TensorUid.stats_ragged_offset), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT64) if cfg.is_ragged else None

    if cfg.is_ragged:
        q.set_ragged_offset(q_ragged_offset)
        if cfg.with_ragged_offset_multiplier:
            q.set_ragged_offset_multiplier(cfg.d_qk)
    if kv_packed(cfg):
        # Ragged Q over PAGED K/V leaves the page pools dense (no K/V offsets).
        k.set_ragged_offset(k_ragged_offset)
        v.set_ragged_offset(v_ragged_offset)
        if cfg.with_ragged_offset_multiplier:
            k.set_ragged_offset_multiplier(cfg.d_qk)
            v.set_ragged_offset_multiplier(cfg.d_v)

    # Create graph tensors for score_max and score_sum_exp
    score_max = score_sum_exp = sink_token = None
    if cfg.with_score_max:
        score_max = graph.tensor(uid=int(TensorUid.score_max), dim=cfg.shape_stats, stride=cfg.stride_stats, data_type=cudnn.data_type.FLOAT)
        score_max.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    if cfg.with_score_sum_exp:
        score_sum_exp = graph.tensor(uid=int(TensorUid.score_sum_exp), dim=cfg.shape_stats, stride=cfg.stride_stats, data_type=cudnn.data_type.FLOAT)
        score_sum_exp.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    if cfg.with_sink_token:
        sink_token = graph.tensor(uid=int(TensorUid.sink_token), dim=(1, cfg.h_q, 1, 1), stride=(cfg.h_q, 1, 1, 1), data_type=cudnn.data_type.FLOAT)

    attn_scale_value, _ = softmax_scales(cfg)
    attn_scale = graph_attn_scale(cfg, graph, attn_scale_value)
    declared_q, declared_kv = declared_totals(cfg, cfg.total_q, cfg.total_kv) if cfg.is_ragged else (None, None)

    # RoPE pre-processing: apply RoPE to Q and K if enabled. q_rot/k_rot are real outputs
    # (user-bound), not workspace.
    sdpa_q, sdpa_k = q, k
    if getattr(cfg, 'with_rope', False) and not cfg.is_ragged:
        max_s = max(cfg.s_q, cfg.s_kv)
        freqs = graph.tensor(uid=int(TensorUid.rope_freqs), dim=[max_s, 1, 1, cfg.d_qk],
                             stride=[cfg.d_qk, cfg.d_qk, cfg.d_qk, 1], data_type=cudnn.data_type.FLOAT)
        q_rot = graph.rope(input=q, freqs=freqs, name="RoPE_Q")
        q_rot.set_uid(int(TensorUid.q_rot)).set_data_type(cudnn_dtype).set_dim(cfg.shape_q).set_stride(cfg.stride_q)
        k_rot = graph.rope(input=k, freqs=freqs, name="RoPE_K")
        k_rot.set_uid(int(TensorUid.k_rot)).set_data_type(cudnn_dtype).set_dim(cfg.shape_k).set_stride(cfg.stride_k)
        sdpa_q, sdpa_k = q_rot, k_rot

    o, stats = graph.sdpa(
        name="sdpa_forward",
        q=sdpa_q, k=sdpa_k, v=v,
        generate_stats=fwd_stats(cfg),
        attn_scale=attn_scale,
        bias=bias,
        block_mask=block_mask,
        use_alibi_mask=cfg.is_alibi,
        use_padding_mask=cfg.is_padding,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        cu_seq_len_q=cu_seq_len_q,
        cu_seq_len_kv=cu_seq_len_kv,
        diagonal_band_left_bound=cfg.left_bound,
        diagonal_band_right_bound=cfg.right_bound,
        diagonal_alignment=cfg.diag_align,
        dropout=dropout_tuple,
        rng_dump=rng_dump,
        paged_attention_k_table=page_table_k,
        paged_attention_v_table=page_table_v,
        paged_attention_max_seq_len_kv=paged_attention_max_seq_len_kv,
        implementation=cfg.implementation,
        score_max=score_max,
        score_sum_exp=score_sum_exp,
        sink_token=sink_token,
        unfuse_fma=cfg.with_unfuse_fma,
        # Declared packed token totals (first-class total_q/total_kv). The
        # backward graph always declares them; forward declaration is opt-in
        # so it can be fuzzed on/off.
        max_total_seq_len_q=declared_q if (cfg.is_ragged and cfg.declare_total_seq_len) else None,
        max_total_seq_len_kv=declared_kv if (cfg.is_ragged and cfg.declare_total_seq_len) else None,
        stats_use_log2=cfg.with_stats_log2,
        **_lever_kwargs(cfg),
    )

    o.set_uid(int(TensorUid.o)).set_output(True).set_dim(cfg.shape_o).set_stride(cfg.stride_o)
    if cfg.is_ragged:
        o.set_ragged_offset(o_ragged_offset)
        if cfg.with_ragged_offset_multiplier:
            o.set_ragged_offset_multiplier(cfg.d_v)

        if cfg.with_score_max:
            score_max.set_ragged_offset(stats_ragged_offset)
        if cfg.with_score_sum_exp:
            score_sum_exp.set_ragged_offset(stats_ragged_offset)

    if fwd_stats(cfg):
        stats.set_uid(int(TensorUid.stats)).set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim(cfg.shape_stats).set_stride(cfg.stride_stats)
        if cfg.is_ragged:
            stats.set_ragged_offset(stats_ragged_offset)

    if plan:
        # A pin is strict: once ``cfg.plan_pin`` or a pinning ``plan_hook`` selected a plan, a decline is a FAIL, never
        # the WAIVED skip of the default walk (so a ``--repro`` replay of a pinned config cannot look green); a hook
        # that only records the offered plans says so with ``hook.pins = False``.
        pinned = False
        try:
            graph.validate()
            graph.build_operation_graph()
            graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
            _apply_plan_pin(graph, cfg, fuzz=plan_hook is None)
            pinned = bool(getattr(cfg, "plan_pin", None))
            if plan_hook is not None:
                # Test-side plan pin: append / select an explicit plan (strict -- a declined pin raises in check_support / build_plans).
                plan_hook(graph)
                pinned = pinned or bool(getattr(plan_hook, "pins", True))
            graph.check_support()
            graph.build_plans()
            # FROST auto-selection resolved at build_plans (first eligible engine,
            # native fallback on build failure); tally the outcome.
            note_frost_routing(graph, label="fp16-fwd")
        except cudnn.cudnnGraphNotSupportedError as e:
            if pinned:
                print(f"@@@@ Overall result: FAILED, the pinned plan declined. {e}")
                pytest.fail(f"pinned plan declined (a pin is strict): {e}", pytrace=False)
            print(f"@@@@ Overall result: WAIVED, not supported forward graph. {e}")
            pytest.skip("not supported forward graph")
        except RuntimeError as e:
            # AUTO found no forward implementation for this attribute set on this device (e.g. dropout with the
            # packed layouts only the unified backward serves): nothing to test here.
            if "No suitable implementation" not in str(e):
                print(f"@@@@ Overall result: FAILED, unexpected '{e.__class__.__name__}' exception during forward graph build. {e}")
                pytest.fail("unexpected exception during forward graph build", pytrace=False)
            print(f"@@@@ Overall result: WAIVED, no SDPA forward implementation supports this graph. {e}")
            pytest.skip("no SDPA forward implementation supports this graph")
        except Exception as e:
            print(f"@@@@ Overall result: FAILED, unexpected '{e.__class__.__name__}' exception during forward graph build. {e}")
            pytest.fail("unexpected exception during forward graph build", pytrace=False)

    return graph


def _forward_pack(cfg, tensors):
    attn_scale_value, _ = softmax_scales(cfg)
    variant_pack = {
        int(TensorUid.q): tensors.get(TensorUid.q),
        int(TensorUid.container_k) if cfg.is_paged else int(TensorUid.k): tensors.get(TensorUid.container_k) if cfg.is_paged else tensors.get(TensorUid.k),
        int(TensorUid.container_v) if cfg.is_paged else int(TensorUid.v): tensors.get(TensorUid.container_v) if cfg.is_paged else tensors.get(TensorUid.v),
        int(TensorUid.bias): tensors.get(TensorUid.bias),
        int(TensorUid.block_mask): tensors.get(TensorUid.block_mask),
        int(TensorUid.seq_len_q): tensors.get(TensorUid.seq_len_q),
        int(TensorUid.seq_len_kv): tensors.get(TensorUid.seq_len_kv),
        int(TensorUid.cu_seq_len_q): tensors.get(TensorUid.cu_seq_len_q),
        int(TensorUid.cu_seq_len_kv): tensors.get(TensorUid.cu_seq_len_kv),
        int(TensorUid.q_ragged_offset): tensors.get(TensorUid.q_ragged_offset),
        int(TensorUid.k_ragged_offset): tensors.get(TensorUid.k_ragged_offset),
        int(TensorUid.v_ragged_offset): tensors.get(TensorUid.v_ragged_offset),
        int(TensorUid.o_ragged_offset): tensors.get(TensorUid.o_ragged_offset),
        int(TensorUid.stats_ragged_offset): tensors.get(TensorUid.stats_ragged_offset),
        int(TensorUid.o): tensors.get(TensorUid.o),
        int(TensorUid.stats): tensors.get(TensorUid.stats),
        int(TensorUid.score_max): tensors.get(TensorUid.score_max),
        int(TensorUid.score_sum_exp): tensors.get(TensorUid.score_sum_exp),
        int(TensorUid.sink_token): tensors.get(TensorUid.sink_token),
        int(TensorUid.page_table_k): tensors.get(TensorUid.page_table_k),
        int(TensorUid.page_table_v): tensors.get(TensorUid.page_table_v),
        int(TensorUid.seed): tensors.get(TensorUid.seed),
        int(TensorUid.offset): tensors.get(TensorUid.offset),
        int(TensorUid.rng_dump): tensors.get(TensorUid.rng_dump),
        # RoPE: freqs + real Q_rot/K_rot output buffers (user-allocated, saved across fwd→bwd).
        int(TensorUid.rope_freqs): tensors.get(TensorUid.rope_freqs),
        int(TensorUid.q_rot): tensors.get(TensorUid.q_rot),
        int(TensorUid.k_rot): tensors.get(TensorUid.k_rot),
    }
    variant_pack = {k: v for k, v in variant_pack.items() if v is not None}
    _bind_attn_scale(cfg, variant_pack, attn_scale_value)

    return variant_pack


def create_backward_graph(cfg, tensors, cudnn_handle, max_t_q, max_t_kv, plan=True):
    """Declare the backward graph and its variant pack; ``plan=False`` returns it un-planned (see create_forward_graph)."""
    graph = _plan_backward_graph(cfg, cudnn_handle, max_t_q, max_t_kv, plan)
    return graph, _backward_pack(cfg, tensors)


def _plan_backward_graph(cfg, cudnn_handle, max_t_q, max_t_kv, plan=True):
    cudnn_dtype = convert_to_cudnn_type(cfg.data_type)
    stream = torch.cuda.current_stream().cuda_stream
    cudnn.set_stream(handle=cudnn_handle, stream=stream)
    sm_version = torch.cuda.get_device_capability()[0] * 10 + torch.cuda.get_device_capability()[1]

    graph = cudnn.pygraph(
        io_data_type=cudnn_dtype,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=cudnn_handle,
        sm_version=sm_version
    )

    # When RoPE is enabled, SDPA-bwd consumes the rotated Q/K (saved from fwd) and outputs
    # gradients wrt them; rope_backward then maps those to gradients wrt the original Q/K.
    rope_active = getattr(cfg, 'with_rope', False) and not cfg.is_ragged
    q_uid_in = TensorUid.q_rot if rope_active else TensorUid.q
    k_uid_in = TensorUid.k_rot if rope_active else TensorUid.k
    dq_uid_out = TensorUid.dQ_rot if rope_active else TensorUid.dQ
    dk_uid_out = TensorUid.dK_rot if rope_active else TensorUid.dK

    q = graph.tensor(uid=int(q_uid_in), dim=cfg.shape_q, stride=cfg.stride_q, data_type=cudnn_dtype)
    k = graph.tensor(uid=int(k_uid_in), dim=cfg.shape_k, stride=cfg.stride_k, data_type=cudnn_dtype)
    v = graph.tensor(uid=int(TensorUid.v), dim=cfg.shape_v, stride=cfg.stride_v, data_type=cudnn_dtype)
    o = graph.tensor(uid=int(TensorUid.o), dim=cfg.shape_o, stride=cfg.stride_o, data_type=cudnn_dtype)
    dO = graph.tensor(uid=int(TensorUid.dO), dim=cfg.shape_o, stride=cfg.stride_o, data_type=cudnn_dtype)
    stats = graph.tensor(uid=int(TensorUid.stats), dim=cfg.shape_stats, stride=cfg.stride_stats, data_type=cudnn.data_type.FLOAT)

    bias_dim = (1, cfg.h_q, cfg.s_q, cfg.s_kv)
    bias_stride = (cfg.h_q * cfg.s_q * cfg.s_kv, cfg.s_q * cfg.s_kv, cfg.s_kv, 1)
    bias = graph.tensor(uid=int(TensorUid.bias), dim=bias_dim, stride=bias_stride, data_type=cudnn_dtype) if cfg.is_bias else None
    # with_dbias=False requests the bias input without its gradient; the dBias comparison below is skipped when the
    # tensor is absent.
    dBias = graph.tensor(uid=int(TensorUid.dBias), dim=bias_dim, stride=bias_stride, data_type=cudnn_dtype) if cfg.is_bias and getattr(cfg, "with_dbias", True) and not(cfg.d_qk == 256 and cfg.d_v == 256) else None
    cfg.has_dbias = dBias is not None  # the allocation table always holds a dBias buffer; key the checks on the graph tensor

    seq_len_q = graph.tensor(uid=int(TensorUid.seq_len_q), dim=(cfg.batches,), stride=(1,), data_type=cudnn.data_type.INT32) if (cfg.is_padding and not cfg.is_cu_seq_len_q()) else None
    seq_len_kv = graph.tensor(uid=int(TensorUid.seq_len_kv), dim=(cfg.batches,), stride=(1,), data_type=cudnn.data_type.INT32) if (cfg.is_padding and not cfg.is_cu_seq_len_kv()) else None
    cu_seq_len_q = graph.tensor(uid=int(TensorUid.cu_seq_len_q), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT32) if cfg.is_cu_seq_len_q() else None
    cu_seq_len_kv = graph.tensor(uid=int(TensorUid.cu_seq_len_kv), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT32) if cfg.is_cu_seq_len_kv() else None

    seed = offset = dropout_tuple = None
    if cfg.is_dropout:
        seed = graph.tensor(uid=int(TensorUid.seed), dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64)
        offset = graph.tensor(uid=int(TensorUid.offset), dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64)
        dropout_tuple = (cfg.dropout_prob, seed, offset)

    sink_token = dSink_token = None
    if cfg.with_sink_token:
        sink_token = graph.tensor(uid=int(TensorUid.sink_token), dim=(1, cfg.h_q, 1, 1), stride=(cfg.h_q, 1, 1, 1), data_type=cudnn.data_type.FLOAT)
        dSink_token = graph.tensor(uid=int(TensorUid.dSink_token), dim=(1, cfg.h_q, 1, 1), stride=(cfg.h_q, 1, 1, 1), data_type=cudnn.data_type.FLOAT)

    # The backward consumes the forward's Q as allocated: under the pre-folded contract that is the
    # folded Q, so the backward (no lever attributes -- they are forward-only) scales with ln 2.
    _, attn_scale_value = softmax_scales(cfg)
    attn_scale = graph_attn_scale(cfg, graph, attn_scale_value)
    if cfg.is_ragged:
        max_t_q, max_t_kv = declared_totals(cfg, max_t_q, max_t_kv)

    dQ, dK, dV = graph.sdpa_backward(
        name="sdpa_backward",
        q=q, k=k, v=v, o=o, dO=dO, stats=stats,
        attn_scale=attn_scale,
        bias=bias,
        dBias=dBias,
        use_alibi_mask=cfg.is_alibi,
        use_padding_mask=cfg.is_padding,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        cu_seq_len_q=cu_seq_len_q,
        cu_seq_len_kv=cu_seq_len_kv,
        max_total_seq_len_q=max_t_q,
        max_total_seq_len_kv=max_t_kv,
        diagonal_band_left_bound=cfg.left_bound,
        diagonal_band_right_bound=cfg.right_bound,
        diagonal_alignment=cfg.diag_align,
        dropout=dropout_tuple,
        use_deterministic_algorithm=cfg.is_determin,
        sink_token=sink_token,
        dSink_token=dSink_token,
        implementation=getattr(cfg, "bwd_implementation", None) or cfg.implementation,
    )

    dQ.set_uid(int(dq_uid_out)).set_output(True).set_dim(cfg.shape_q).set_stride(cfg.stride_q)
    dK.set_uid(int(dk_uid_out)).set_output(True).set_dim(cfg.shape_k).set_stride(cfg.stride_k)
    dV.set_uid(int(TensorUid.dV)).set_output(True).set_dim(cfg.shape_v).set_stride(cfg.stride_v)

    if rope_active:
        max_s = max(cfg.s_q, cfg.s_kv)
        freqs_b = graph.tensor(uid=int(TensorUid.rope_freqs), dim=[max_s, 1, 1, cfg.d_qk],
                               stride=[cfg.d_qk, cfg.d_qk, cfg.d_qk, 1], data_type=cudnn.data_type.FLOAT)
        dQ_orig = graph.rope_backward(dY=dQ, freqs=freqs_b, name="RoPE_BWD_Q")
        dQ_orig.set_uid(int(TensorUid.dQ)).set_output(True).set_data_type(cudnn_dtype).set_dim(cfg.shape_q).set_stride(cfg.stride_q)
        dK_orig = graph.rope_backward(dY=dK, freqs=freqs_b, name="RoPE_BWD_K")
        dK_orig.set_uid(int(TensorUid.dK)).set_output(True).set_data_type(cudnn_dtype).set_dim(cfg.shape_k).set_stride(cfg.stride_k)

    if cfg.is_ragged:
        q_ragged_offset = graph.tensor(uid=int(TensorUid.q_ragged_offset), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT64)
        k_ragged_offset = graph.tensor(uid=int(TensorUid.k_ragged_offset), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT64)
        v_ragged_offset = graph.tensor(uid=int(TensorUid.v_ragged_offset), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT64)
        o_ragged_offset = graph.tensor(uid=int(TensorUid.o_ragged_offset), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT64)
        stats_ragged_offset = graph.tensor(uid=int(TensorUid.stats_ragged_offset), dim=(cfg.batches + 1,), stride=(1,), data_type=cudnn.data_type.INT64)
        q.set_ragged_offset(q_ragged_offset)
        k.set_ragged_offset(k_ragged_offset)
        v.set_ragged_offset(v_ragged_offset)
        o.set_ragged_offset(o_ragged_offset)
        stats.set_ragged_offset(stats_ragged_offset)
        dQ.set_ragged_offset(q_ragged_offset)
        dK.set_ragged_offset(k_ragged_offset)
        dV.set_ragged_offset(v_ragged_offset)
        dO.set_ragged_offset(o_ragged_offset)
        if cfg.with_ragged_offset_multiplier:
            for tensor in (q, k, dQ, dK):
                tensor.set_ragged_offset_multiplier(cfg.d_qk)
            for tensor in (v, o, dV, dO):
                tensor.set_ragged_offset_multiplier(cfg.d_v)

    if plan:
        try:
            graph.validate()
            graph.build_operation_graph()
            graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
            graph.check_support()
            graph.build_plans()
            note_frost_routing(graph, label="fp16-bwd")
        except cudnn.cudnnGraphNotSupportedError as e:
            print(f"@@@@ Overall result: WAIVED, not supported backward graph. {e}")
            pytest.skip("not supported backward graph")
        except RuntimeError as e:
            # AUTO found no implementation for this attribute set on this device (e.g. cumulative sequence
            # lengths off SM10x): nothing to test, the per-implementation surfaces are exercised elsewhere.
            if "No suitable implementation" not in str(e):
                print(f"@@@@ Overall result: FAILED, unexpected '{e.__class__.__name__}' exception during backward graph build. {e}")
                pytest.fail("unexpected exception during backward graph build", pytrace=False)
            print(f"@@@@ Overall result: WAIVED, no SDPA backward implementation supports this graph. {e}")
            pytest.skip("no SDPA backward implementation supports this graph")
        except Exception as e:
            print(f"@@@@ Overall result: FAILED, unexpected '{e.__class__.__name__}' exception during backward graph build. {e}")
            pytest.fail("unexpected exception during backward graph build", pytrace=False)

    return graph


def _backward_pack(cfg, tensors):
    _, attn_scale_value = softmax_scales(cfg)
    variant_pack = {
        int(TensorUid.q): tensors.get(TensorUid.q),
        int(TensorUid.k): tensors.get(TensorUid.k),
        int(TensorUid.v): tensors.get(TensorUid.v),
        int(TensorUid.o): tensors.get(TensorUid.o),
        int(TensorUid.stats): tensors.get(TensorUid.stats),
        int(TensorUid.sink_token): tensors.get(TensorUid.sink_token),
        int(TensorUid.dSink_token): tensors.get(TensorUid.dSink_token),
        int(TensorUid.dQ): tensors.get(TensorUid.dQ),
        int(TensorUid.dK): tensors.get(TensorUid.dK),
        int(TensorUid.dV): tensors.get(TensorUid.dV),
        int(TensorUid.dO): tensors.get(TensorUid.dO),
        int(TensorUid.bias): tensors.get(TensorUid.bias),
        int(TensorUid.dBias): tensors.get(TensorUid.dBias) if getattr(cfg, "has_dbias", True) else None,
        int(TensorUid.seq_len_q): tensors.get(TensorUid.seq_len_q),
        int(TensorUid.seq_len_kv): tensors.get(TensorUid.seq_len_kv),
        int(TensorUid.cu_seq_len_q): tensors.get(TensorUid.cu_seq_len_q),
        int(TensorUid.cu_seq_len_kv): tensors.get(TensorUid.cu_seq_len_kv),
        int(TensorUid.q_ragged_offset): tensors.get(TensorUid.q_ragged_offset),
        int(TensorUid.k_ragged_offset): tensors.get(TensorUid.k_ragged_offset),
        int(TensorUid.v_ragged_offset): tensors.get(TensorUid.v_ragged_offset),
        int(TensorUid.o_ragged_offset): tensors.get(TensorUid.o_ragged_offset),
        int(TensorUid.stats_ragged_offset): tensors.get(TensorUid.stats_ragged_offset),
        int(TensorUid.seed): tensors.get(TensorUid.seed),
        int(TensorUid.offset): tensors.get(TensorUid.offset),
        # RoPE bwd: freqs + saved Q_rot/K_rot inputs + dQ_rot/dK_rot intermediates.
        int(TensorUid.rope_freqs): tensors.get(TensorUid.rope_freqs),
        int(TensorUid.q_rot): tensors.get(TensorUid.q_rot),
        int(TensorUid.k_rot): tensors.get(TensorUid.k_rot),
        int(TensorUid.dQ_rot): tensors.get(TensorUid.dQ_rot),
        int(TensorUid.dK_rot): tensors.get(TensorUid.dK_rot),
    }
    variant_pack = {k: v for k, v in variant_pack.items() if v is not None}
    _bind_attn_scale(cfg, variant_pack, attn_scale_value)

    return variant_pack


def check_deterministic(cfg, tensors, allocs, bwd_graph, bwd_pack, cudnn_handle, request):
    if not cfg.is_determin:
        return
    
    dQ_gpu = tensors.get(TensorUid.dQ)
    dK_gpu = tensors.get(TensorUid.dK)
    dV_gpu = tensors.get(TensorUid.dV)
    dBias_gpu = tensors.get(TensorUid.dBias)
    workspace = allocs[TensorUid.workspace]

    dQ_gpu_rerun = dQ_gpu.clone().detach()
    dK_gpu_rerun = dK_gpu.clone().detach()
    dV_gpu_rerun = dV_gpu.clone().detach()
    if cfg.is_bias and getattr(cfg, "has_dbias", True):
        dBias_gpu_rerun = dBias_gpu.clone().detach()
    
    torch.fill_(dQ_gpu, float("nan"))
    torch.fill_(dK_gpu, float("nan"))
    torch.fill_(dV_gpu, float("nan"))
    if cfg.is_bias and getattr(cfg, "has_dbias", True):
        torch.fill_(dBias_gpu, float("nan"))
    bwd_graph.execute(bwd_pack, workspace[0], cudnn_handle)
    torch.cuda.synchronize()

    determin_err_count = 0
    determin_err_count += exact_equal(dQ_gpu, dQ_gpu_rerun, tag="dQ_determin", disp_elems=request.config.getoption("--diffs"))
    determin_err_count += exact_equal(dK_gpu, dK_gpu_rerun, tag="dK_determin", disp_elems=request.config.getoption("--diffs"))
    determin_err_count += exact_equal(dV_gpu, dV_gpu_rerun, tag="dV_determin", disp_elems=request.config.getoption("--diffs"))
    if cfg.is_bias and getattr(cfg, "has_dbias", True) and not(cfg.d_qk == 256 and cfg.d_v == 256):
        determin_err_count += exact_equal(dBias_gpu, dBias_gpu_rerun, tag="dBias_determin", disp_elems=request.config.getoption("--diffs"))
    # NOTE: dSink_token is implemented non-deterministically (even if determinism enabled),
    # therefore not included in this check.

    if determin_err_count != 0:
        print("@@@@ Overall result: FAILED, determinism check failed - outputs differ between runs.")
        pytest.fail("determinism check failed", pytrace=False)
    print("@@@@ Determinism check: PASSED, dQ, dK, dV" + 
          (", dBias" if cfg.is_bias and getattr(cfg, "has_dbias", True) else "") + " bitwise match between runs.")


def execute_graph(graph, variant_pack, allocs, tensors, cudnn_handle, request, label="Graph"):
    workspace = alloc_tensor(graph.get_workspace_size(), torch.uint8)
    allocs[TensorUid.workspace] = workspace
    tensors[TensorUid.workspace] = workspace[0]

    if request.config.getoption("--perf"):
        timing_method = request.config.getoption("--timing_method")
        if timing_method == "cupti":
            times_ms = time_execution_cupti(graph.execute, variant_pack, workspace[0], cudnn_handle)
        else:
            times_ms = time_execution(graph.execute, variant_pack, workspace[0], cudnn_handle)
        print(f"@@@@ {label} graph.execute median_time_ms={times_ms.median().item():.3f} ({timing_method})")
        profile_execution(graph.execute, variant_pack, workspace[0], cudnn_handle)

    if label == "Forward":
        execute_forward(graph, variant_pack, workspace[0], cudnn_handle)
    else:
        graph.execute(variant_pack, workspace[0], cudnn_handle)
    torch.cuda.synchronize()

    if workspace[1] is not None and not torch.all(workspace[1]==-1).item():
        print(f"@@@@ Overall result: FAILED, {label} workspace overwritten outside its boundaries.")
        print(workspace[1])
        pytest.fail(f"{label} workspace overwritten outside boundaries", pytrace=False)


def compute_and_compare_reference(cfg, allocs, tensors, diffs):
    origins = cfg.ragged_origin_rows or {}
    cudnn_version = LooseVersion(cudnn.backend_version_string())

    q_gpu = tensors.get(TensorUid.q)
    k_gpu = tensors.get(TensorUid.k)
    v_gpu = tensors.get(TensorUid.v)
    dO_gpu = tensors.get(TensorUid.dO)
    seq_len_q_gpu = tensors.get(TensorUid.seq_len_q)
    seq_len_kv_gpu = tensors.get(TensorUid.seq_len_kv)
    cu_seq_len_q_gpu = tensors.get(TensorUid.cu_seq_len_q)
    cu_seq_len_kv_gpu = tensors.get(TensorUid.cu_seq_len_kv)
    block_mask_gpu = tensors.get(TensorUid.block_mask)
    bias_gpu = tensors.get(TensorUid.bias)
    rng_dump_gpu = tensors.get(TensorUid.rng_dump)
    score_max_gpu = tensors.get(TensorUid.score_max)
    score_sum_exp_gpu = tensors.get(TensorUid.score_sum_exp)
    sink_token_gpu = tensors.get(TensorUid.sink_token)

    q_ref = q_gpu.detach().float()
    k_ref = k_gpu.detach().float()
    v_ref = v_gpu.detach().float()

    # Apply RoPE to reference Q and K if enabled
    if getattr(cfg, 'with_rope', False) and not cfg.is_ragged:
        freqs_gpu = tensors.get(TensorUid.rope_freqs)
        d2 = cfg.d_qk // 2
        # freqs: [max_s, 1, 1, D], angles are in [:, 0, 0, :d2]
        # Q is BHSD: [B, H, S_q, D]
        angles_q = freqs_gpu[:cfg.s_q, 0, 0, :d2].float()  # [S_q, d2]
        cos_q = torch.cos(angles_q).unsqueeze(0).unsqueeze(0)  # [1, 1, S_q, d2]
        sin_q = torch.sin(angles_q).unsqueeze(0).unsqueeze(0)
        q1, q2 = q_ref[..., :d2], q_ref[..., d2:]
        q_ref = torch.cat([q1 * cos_q - q2 * sin_q, q2 * cos_q + q1 * sin_q], dim=-1)

        angles_k = freqs_gpu[:cfg.s_kv, 0, 0, :d2].float()  # [S_kv, d2]
        cos_k = torch.cos(angles_k).unsqueeze(0).unsqueeze(0)
        sin_k = torch.sin(angles_k).unsqueeze(0).unsqueeze(0)
        k1, k2 = k_ref[..., :d2], k_ref[..., d2:]
        k_ref = torch.cat([k1 * cos_k - k2 * sin_k, k2 * cos_k + k1 * sin_k], dim=-1)

        # Round-trip through input dtype to match GPU path (RoPE kernel writes f16/bf16 workspace)
        q_ref = q_ref.to(cfg.data_type).float()
        k_ref = k_ref.to(cfg.data_type).float()

    dO_ref = dO_gpu.detach().float() if dO_gpu is not None else None
    # The reference accepts the per-batch seq_lens in either form: explicit seq_len_*
    # tensors or the cumulative cu_seq_len_* tensors (recovered via consecutive diffs).
    def _to_seq_len_ref(seq_len_gpu, cu_seq_len_gpu):
        if seq_len_gpu is not None:
            return seq_len_gpu.flatten().detach()
        if cu_seq_len_gpu is not None:
            cu = cu_seq_len_gpu.flatten().detach()
            return (cu[1:] - cu[:-1]).to(torch.int32)
        return None

    seq_len_q_ref = _to_seq_len_ref(seq_len_q_gpu, cu_seq_len_q_gpu)
    seq_len_kv_ref = _to_seq_len_ref(seq_len_kv_gpu, cu_seq_len_kv_gpu)
    block_mask_ref = block_mask_gpu.detach() if block_mask_gpu is not None else None
    bias_ref = bias_gpu.detach().float() if bias_gpu is not None else None
    rng_dump_ref = rng_dump_gpu.detach().float() if rng_dump_gpu is not None else None
    sink_token_ref = sink_token_gpu.detach().float() if sink_token_gpu is not None else None

    if cfg.is_ragged:
        q_ref = convert_packed_to_uniform(q_ref, seq_len_q_ref, cfg.s_q, origins=origins.get("q"))
    if kv_packed(cfg):
        k_ref = convert_packed_to_uniform(k_ref, seq_len_kv_ref, cfg.s_kv, origins=origins.get("k"))
        v_ref = convert_packed_to_uniform(v_ref, seq_len_kv_ref, cfg.s_kv, origins=origins.get("v"))
    if cfg.is_ragged and cfg.is_train:
        dO_ref = convert_packed_to_uniform(dO_ref, seq_len_q_ref, cfg.s_q, origins=origins.get("o"))

    # Must match the allocation capacity: first-class total_q/total_kv when
    # set, else the guaranteed-surplus packed capacity (GitHub #624).
    max_t_q = (cfg.total_q or packed_token_capacity(seq_len_q_ref.tolist())) if cfg.is_ragged else None
    max_t_kv = (cfg.total_kv or packed_token_capacity(seq_len_kv_ref.tolist())) if cfg.is_ragged else None

    # The reference sees the Q the kernel saw (folded under attn_scale_prefolded) with the matching scale.
    _, attn_scale = softmax_scales(cfg)

    ret = compute_ref(
        q_ref, k_ref, v_ref,
        attn_scale=attn_scale,
        bias=bias_ref,
        block_mask=block_mask_ref,
        is_alibi=cfg.is_alibi,
        padding=(seq_len_q_ref, seq_len_kv_ref) if cfg.is_padding else None,
        left_bound=cfg.left_bound,
        right_bound=cfg.right_bound,
        diag_align=cfg.diag_align,
        dropout_prob=cfg.dropout_prob,
        dropout_mask=rng_dump_ref,
        sink_token=sink_token_ref,
        torch_type=cfg.data_type,
    )

    o_ref, stats_ref, score_max_ref, score_sum_exp_ref = ret

    o_gpu = tensors.get(TensorUid.o)
    stats_gpu = tensors.get(TensorUid.stats)

    if cfg.is_padding and not cfg.is_ragged:
        for i, m in enumerate(seq_len_q_ref):
            o_ref[i, :, m:, :] = 0
            o_gpu[i, :, m:, :] = 0
            if fwd_stats(cfg):
                if cudnn_version < "9.14.0":
                    stats_ref[i, :, m:, :] = 0
                    stats_gpu[i, :, m:, :] = 0
                    if cfg.with_stats_log2:
                        allocs["stats_log2"][0][i, :, m:, :] = 0
                else:
                    stats_ref[i, :, m:, :] = -float("inf")
            # zero out padded regions for score_max and score_sum_exp
            if cfg.with_score_max:
                score_max_ref[i, :, m:, :] = 0
                score_max_gpu[i, :, m:, :] = 0
            if cfg.with_score_sum_exp:
                score_sum_exp_ref[i, :, m:, :] = 0
                score_sum_exp_gpu[i, :, m:, :] = 0

    # Inference has no gradient reference; the training branches below populate it.
    dQ_ref = dK_ref = dV_ref = dBias_ref = dSink_token_ref = None
    if cfg.is_train:
        # Use the O the bwd kernel actually consumes for D = rowsum(dO * O): a separately
        # rounded o_ref shifts D, which injected negative-score rows amplify into dK/dQ.
        o_bwd_ref = o_gpu.detach().float()
        if cfg.is_ragged:
            o_bwd_ref = convert_packed_to_uniform(o_bwd_ref, seq_len_q_ref, cfg.s_q, origins=origins.get("o"))
        bwd_ret = compute_ref_backward(
            q_ref, k_ref, v_ref, o_bwd_ref, dO_ref,
            attn_scale=attn_scale,
            bias=bias_ref,
            is_alibi=cfg.is_alibi,
            padding=(seq_len_q_ref, seq_len_kv_ref) if cfg.is_padding else None,
            left_bound=cfg.left_bound,
            right_bound=cfg.right_bound,
            diag_align=cfg.diag_align,
            dropout_prob=cfg.dropout_prob,
            dropout_mask=rng_dump_ref,
            sink_token=sink_token_ref,
            torch_type=cfg.data_type,
        )
        dQ_ref, dK_ref, dV_ref, dBias_ref, dSink_token_ref = bwd_ret

        # When RoPE is active, compute_ref_backward returned gradients wrt the rotated Q/K.
        # Apply RoPE-bwd (rotation by -theta) to obtain gradients wrt the original Q/K.
        if getattr(cfg, 'with_rope', False) and not cfg.is_ragged:
            d2 = cfg.d_qk // 2
            freqs_gpu = tensors.get(TensorUid.rope_freqs)
            angles_q = freqs_gpu[:cfg.s_q, 0, 0, :d2].float()
            cos_q = torch.cos(angles_q).unsqueeze(0).unsqueeze(0)
            sin_q = torch.sin(angles_q).unsqueeze(0).unsqueeze(0)
            dQ_lo, dQ_hi = dQ_ref[..., :d2], dQ_ref[..., d2:]
            dQ_ref = torch.cat([dQ_lo * cos_q + dQ_hi * sin_q,
                                -dQ_lo * sin_q + dQ_hi * cos_q], dim=-1)
            angles_k = freqs_gpu[:cfg.s_kv, 0, 0, :d2].float()
            cos_k = torch.cos(angles_k).unsqueeze(0).unsqueeze(0)
            sin_k = torch.sin(angles_k).unsqueeze(0).unsqueeze(0)
            dK_lo, dK_hi = dK_ref[..., :d2], dK_ref[..., d2:]
            dK_ref = torch.cat([dK_lo * cos_k + dK_hi * sin_k,
                                -dK_lo * sin_k + dK_hi * cos_k], dim=-1)
            # Match dtype round-trip (rope_bwd kernel writes back in input dtype).
            dQ_ref = dQ_ref.to(cfg.data_type).float()
            dK_ref = dK_ref.to(cfg.data_type).float()

    if cfg.is_train and cfg.is_padding:
        for i, (m, n) in enumerate(zip(seq_len_q_ref, seq_len_kv_ref)):
            dQ_ref[i, :, m:, :] = 0
            dK_ref[i, :, n:, :] = 0
            dV_ref[i, :, n:, :] = 0

    if cfg.is_ragged:
        o_ref = convert_uniform_to_packed(o_ref, seq_len_q_ref, max_t_q, origins=origins.get("o"))
        if cfg.with_score_max:
            score_max_ref = convert_uniform_to_packed(score_max_ref, seq_len_q_ref, max_t_q, origins=origins.get("stats"))
        if cfg.with_score_sum_exp:
            score_sum_exp_ref = convert_uniform_to_packed(score_sum_exp_ref, seq_len_q_ref, max_t_q, origins=origins.get("stats"))
    if cfg.is_train and cfg.is_ragged:
        dQ_ref = convert_uniform_to_packed(dQ_ref, seq_len_q_ref, max_t_q, origins=origins.get("q"))
        dK_ref = convert_uniform_to_packed(dK_ref, seq_len_kv_ref, max_t_kv, origins=origins.get("k"))
        dV_ref = convert_uniform_to_packed(dV_ref, seq_len_kv_ref, max_t_kv, origins=origins.get("v"))
    if fwd_stats(cfg) and cfg.is_ragged:
        # Packed Stats whenever the forward produced them (training or an explicit fwd_stats request).
        stats_ref = convert_uniform_to_packed(stats_ref, seq_len_q_ref, max_t_q, origins=origins.get("stats"))

    # Print hash and stats BEFORE comparison (approx_equal destroys tensor contents)
    print_tensor_stats(allocs[TensorUid.o][0], tag="o_gpu")
    if fwd_stats(cfg):
        print_tensor_stats(allocs[TensorUid.stats][0], tag="stats_gpu")
    if not cfg.is_infer:
        print_tensor_stats(allocs[TensorUid.dQ][0], tag="dQ_gpu")
        print_tensor_stats(allocs[TensorUid.dK][0], tag="dK_gpu")
        print_tensor_stats(allocs[TensorUid.dV][0], tag="dV_gpu")
        if cfg.is_bias and getattr(cfg, "has_dbias", True):
            print_tensor_stats(allocs[TensorUid.dBias][0], tag="dBias_gpu")
        if cfg.with_sink_token:
            print_tensor_stats(allocs[TensorUid.dSink_token][0], tag="dSink_token_gpu")

    # Sanity check: fail if output is all NaN (indicates computation failure)
    # o_tensor = allocs[TensorUid.o][0]
    # nan_ratio = torch.isnan(o_tensor).sum().item() / o_tensor.numel()
    # if nan_ratio > 0.5:
    #     print(f"%%%% ERROR: Output is {nan_ratio*100:.1f}% NaN - computation likely failed")
    #     pytest.fail(f"Output is {nan_ratio*100:.1f}% NaN - computation failed", pytrace=False)

    # Compare tensors (note: approx_equal fills tensors with NaN for boundary checks)
    err_count = 0
    err_count += approx_equal(allocs[TensorUid.o], o_ref, atol=2e-2, rtol=2e-2, tag="o", disp_elems=diffs)
    if cfg.with_score_max:
        all_masked = torch.isinf(score_max_ref) & (score_max_ref < 0)
        if all_masked.any():
            score_max_ref[all_masked] = 0
            allocs[TensorUid.score_max][0][all_masked] = 0
        err_count += approx_equal(allocs[TensorUid.score_max], score_max_ref, atol=2e-2, rtol=2e-2, tag="score_max", disp_elems=diffs)
    if cfg.with_score_sum_exp:
        err_count += approx_equal(allocs[TensorUid.score_sum_exp], score_sum_exp_ref, atol=2e-2, rtol=2e-2, tag="score_sum_exp", disp_elems=diffs)

    if fwd_stats(cfg):
        if cfg.with_stats_log2 and not cfg.is_train:
            # An inference forward with base-2 stats: nothing restored them to the natural log.
            err_count += approx_equal(allocs[TensorUid.stats], stats_ref * math.log2(math.e), atol=2e-2, rtol=2e-2, tag="stats_log2", disp_elems=diffs)
        else:
            err_count += approx_equal(allocs[TensorUid.stats], stats_ref, atol=2e-2, rtol=2e-2, tag="stats", disp_elems=diffs)
        if cfg.with_stats_log2 and cfg.is_train:
            # The forward's own output, snapshotted before the natural-log restore that fed the backward.
            err_count += approx_equal(allocs["stats_log2"], stats_ref * math.log2(math.e), atol=2e-2, rtol=2e-2, tag="stats_log2", disp_elems=diffs)
    if cfg.is_train:
        # bf16 dQ bound: one bf16 step of a dS term below 2 (2^-7) times the largest |K| of the test data (4).
        dq_atol = 2e-2 if cfg.data_type == torch.float16 else 3.2e-2
        dkv_atol = 2e-2 if cfg.data_type == torch.float16 else 7e-2
        err_count += approx_equal(allocs[TensorUid.dQ], dQ_ref, atol=dq_atol, rtol=2e-2, tag="dQ", disp_elems=diffs)
        err_count += approx_equal(allocs[TensorUid.dK], dK_ref, atol=dkv_atol, rtol=2e-2, tag="dK", disp_elems=diffs)
        err_count += approx_equal(allocs[TensorUid.dV], dV_ref, atol=dkv_atol, rtol=2e-2, tag="dV", disp_elems=diffs)
    if cfg.is_train and cfg.is_bias and getattr(cfg, "has_dbias", True) and not(cfg.d_qk == 256 and cfg.d_v == 256):
        err_count += approx_equal(allocs[TensorUid.dBias], dBias_ref, atol=2e-2, rtol=2e-2, tag="dBias", disp_elems=diffs)
    if cfg.is_train and cfg.with_sink_token:
        err_count += approx_equal(allocs[TensorUid.dSink_token], dSink_token_ref, atol=4e-2, rtol=2e-2, tag="dSink_token", disp_elems=diffs)

    if err_count != 0:
        print("@@@@ Overall result: FAILED, disallowed mismatches")
        pytest.fail("disallowed mismatches", pytrace=False)
    else:
        print("@@@@ Overall result: PASSED, everything looks good!")


def cleanup_tensors(allocs):
    for uid in list(allocs.keys()):
        entry = allocs.get(uid)
        if entry is not None and entry[0] is not None:
            del allocs[uid]
    torch.cuda.empty_cache()


def _page_descriptors(cfg):
    # Page-pool strides depend on the physical layout, including singleton axes.
    # Run the same layout operations on metadata so planning needs no device input.
    pages = {}
    if cfg.is_paged:
        layout = getattr(cfg, "paged_pool_layout", None) or "hnd"
        for shape, strides, pool, table in (
            (cfg.shape_k, cfg.stride_k, TensorUid.container_k, TensorUid.page_table_k),
            (cfg.shape_v, cfg.stride_v, TensorUid.container_v, TensorUid.page_table_v),
        ):
            dense = torch.empty_strided(shape, strides, dtype=cfg.data_type, device="meta")
            pages[pool], pages[table] = create_container_and_page_table(dense, cfg.block_size, layout=layout)
    return pages


@with_rebind
def exec_sdpa(cfg, request, cudnn_handle, tensor_initializer=None, tensor_checker=None, plan_hook=None):
    if request.config.option.dryrun:
        pytest.skip("dry run mode")

    validate_config(cfg)

    perf = request.config.getoption("--perf")
    early = mhas_random_fraction() < 1
    if early:
        fwd_graph = _plan_forward_graph(cfg, _page_descriptors(cfg), cudnn_handle, plan_hook=plan_hook)
        bwd_graph = _plan_backward_graph(cfg, cudnn_handle, *_packed_capacities(cfg)) if cfg.is_train else None

    rng_data_gen = torch.Generator(device="cuda").manual_seed(cfg.rng_data_seed)
    allocs, tensors, max_t_q, max_t_kv = allocate_tensors(cfg, rng_data_gen, perf=perf)
    if tensor_initializer is not None:
        tensor_initializer(tensors, rng_data_gen)

    if early:
        fwd_pack = _forward_pack(cfg, tensors)
        bwd_pack = _backward_pack(cfg, tensors) if cfg.is_train else None
    else:
        fwd_graph, fwd_pack = create_forward_graph(cfg, tensors, cudnn_handle, plan_hook=plan_hook)
        bwd_graph, bwd_pack = create_backward_graph(cfg, tensors, cudnn_handle, max_t_q, max_t_kv) if cfg.is_train else (None, None)

    execute_graph(fwd_graph, fwd_pack, allocs, tensors, cudnn_handle, request, label="Forward")

    if cfg.is_train and cfg.with_stats_log2:
        # The forward wrote base-2 stats. Keep them for the comparison and hand the backward the
        # natural-log form it consumes, as a training caller would (-inf rows are unaffected).
        stats_gpu = tensors.get(TensorUid.stats)
        allocs["stats_log2"] = (stats_gpu.clone(), None, None)
        stats_gpu.mul_(math.log(2.0))

    if cfg.is_train:
        execute_graph(bwd_graph, bwd_pack, allocs, tensors, cudnn_handle, request, label="Backward")
        check_deterministic(cfg, tensors, allocs, bwd_graph, bwd_pack, cudnn_handle, request)

    if tensor_checker is not None:
        tensor_checker(tensors)

    if not perf:
        compute_and_compare_reference(cfg, allocs, tensors, request.config.getoption("--diffs"))
    cleanup_tensors(allocs)


# Knob sets every offered engine is pinned to by exec_sdpa_every_plan, on top of the heuristic list. A set outside an
# engine's domain is a typed decline, so one grid serves every row.
FWD_KNOB_GRID = [{}] + [
    {cudnn.knob_type.TILE_CGA_M: cga, cudnn.knob_type.SPLIT_KV: split, cudnn.knob_type.PACK_GQA: pack}
    for cga in (1, 2) for split in (1, 3) for pack in (0, 1)
]
BWD_KNOB_GRID = [{}] + [{cudnn.knob_type.TILE_M: tile_m} for tile_m in (16, 32, 64, 128)]


def _plan_label(graph):
    try:
        return graph.get_plan_name_at_index(graph._plan_index)
    except Exception:  # noqa: BLE001  a label only
        return "?"


def _declare_graph_under_test(cfg, tensors, cudnn_handle, max_t_q, max_t_kv):
    """The un-planned graph under test (the forward for inference, else the backward), its pack and knob grid."""
    if cfg.is_infer:
        graph, pack = create_forward_graph(cfg, tensors, cudnn_handle, plan=False)
        if cfg.batch_invariant:
            graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
        return graph, pack, FWD_KNOB_GRID
    return (*create_backward_graph(cfg, tensors, cudnn_handle, max_t_q, max_t_kv, plan=False), BWD_KNOB_GRID)


def _apply_recipe(graph, recipe):
    """Select one plan: ("heur", index) in the heuristic list, or ("pin", engine_id, knobs) appended explicitly."""
    if recipe[0] == "heur":
        graph.select_plan(recipe[1])
    else:
        graph.create_execution_plan(recipe[1], recipe[2])
        graph.select_plan(graph.get_execution_plan_count() - 1)


def _probe_plans(cfg, cudnn_handle):
    """Every distinct plan offered for the graph under test whose check_support passes: the heuristic list, then every
    engine the graph's family offers under each knob set of the grid. Returns (recipes, declined, wrong)."""
    from cudnn.engines.manifest import family_for

    declines = (NotImplementedError, cudnn.cudnnGraphNotSupportedError)
    rng_data_gen = torch.Generator(device="cuda").manual_seed(cfg.rng_data_seed)
    allocs, tensors, max_t_q, max_t_kv = allocate_tensors(cfg, rng_data_gen)
    try:
        graph, _, grid = _declare_graph_under_test(cfg, tensors, cudnn_handle, max_t_q, max_t_kv)
        try:
            graph.validate()
            graph.build_operation_graph()
            graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        except declines as e:
            return [], [f"graph: {type(e).__name__}: {str(e)[:160]}"], []
        family = family_for(graph)
        recipes = [("heur", i) for i in range(graph.get_execution_plan_count())]
        recipes += [("pin", eid, knobs) for eid in (family.offered_ids(graph).values() if family else ()) for knobs in grid]
        served, seen, declined, wrong = [], set(), [], []
        for recipe in recipes:
            try:
                _apply_recipe(graph, recipe)
                name = _plan_label(graph)
                if name in seen:
                    continue
                seen.add(name)
                graph.check_support()
            except declines as e:
                declined.append(f"{type(e).__name__}: {str(e)[:120]}")
                continue
            except Exception as e:  # noqa: BLE001  an untyped failure is reported, not skipped
                wrong.append((recipe, f"check_support raised untyped {type(e).__name__}: {str(e)[:200]}"))
                continue
            served.append((recipe, name))
        return served, declined, wrong
    finally:
        cleanup_tensors(allocs)


def _fill_forward_from_reference(cfg, tensors):
    """Write the reference O and Stats into their buffers, at each port's physical rows, so a backward plan under test
    consumes a correct forward whatever forward plan the default walk would pick (the forward has its own cases)."""
    origins = cfg.ragged_origin_rows or {}
    lens_q = torch.tensor(cfg.seq_len_q, dtype=torch.int32, device="cuda") if cfg.is_padding else None
    lens_kv = torch.tensor(cfg.seq_len_kv, dtype=torch.int32, device="cuda") if cfg.is_padding else None
    q, k, v = (tensors[uid].float() for uid in (TensorUid.q, TensorUid.k, TensorUid.v))
    if cfg.is_ragged:
        q = convert_packed_to_uniform(q, lens_q, cfg.s_q, origins=origins.get("q"))
    if kv_packed(cfg):
        k = convert_packed_to_uniform(k, lens_kv, cfg.s_kv, origins=origins.get("k"))
        v = convert_packed_to_uniform(v, lens_kv, cfg.s_kv, origins=origins.get("v"))
    sink = tensors.get(TensorUid.sink_token)
    o_ref, stats_ref, _, _ = compute_ref(
        q, k, v, attn_scale=softmax_scales(cfg)[1], padding=(lens_q, lens_kv) if cfg.is_padding else None,
        left_bound=cfg.left_bound, right_bound=cfg.right_bound, diag_align=cfg.diag_align,
        sink_token=sink.float() if sink is not None else None, torch_type=cfg.data_type,
    )
    o, stats = tensors[TensorUid.o], tensors[TensorUid.stats]
    if cfg.is_ragged:
        live_q = ragged_live_rows(cfg.seq_len_q, o.shape[0], origins.get("o"), device="cuda")
        o[live_q] = convert_uniform_to_packed(o_ref, lens_q, o.shape[0], origins=origins.get("o"))[live_q].to(o.dtype)
        live_s = ragged_live_rows(cfg.seq_len_q, stats.shape[0], origins.get("stats"), device="cuda")
        stats[live_s] = convert_uniform_to_packed(stats_ref, lens_q, stats.shape[0], origins=origins.get("stats"))[live_s]
    else:
        o.copy_(o_ref.to(o.dtype))
        stats.copy_(stats_ref)


_TE_PORTS = (TensorUid.q, TensorUid.k, TensorUid.v, TensorUid.o, TensorUid.dO, TensorUid.dQ, TensorUid.dK, TensorUid.dV)


def _bind_as_te(cfg, pack, allocs):
    """The pack with every Q/K/V/O/dO/dQ/dK/dV port (and THD Stats) bound as TE binds it: the same storage in the
    layout's natural shape. A plan that reads the bound tensor's shape instead of the graph's dims sees TE's tensor."""
    from .random_config import te_natural_view

    bound = dict(pack)
    for uid in _TE_PORTS + ((TensorUid.stats,) if cfg.is_ragged else ()):
        if int(uid) not in bound or bound[int(uid)] is None:
            continue
        if cfg.is_ragged:
            storage = allocs[uid][0]
            assert storage.data_ptr() == bound[int(uid)].data_ptr(), f"{uid.name}: storage and declared view differ"
            bound[int(uid)] = storage
        elif uid != TensorUid.stats:
            bound[int(uid)] = te_natural_view(cfg.te_layout, bound[int(uid)])
    return bound


def _refuses_nonpositive_runtime_scale(cfg, error):
    """A plan's execute refusing the non-positive runtime attn_scale this case binds."""
    text = str(error)
    return bool(getattr(cfg, "runtime_attn_scale", False)) and _nonpositive_scale(cfg) and text.startswith("runtime attn_scale =") and "needs a positive attn_scale" in text


def _run_recipe(cfg, request, cudnn_handle, recipe, name):
    """Build and run one plan that passed check_support; return a failure description or None. At build_plans only
    NotImplementedError declines (a python plan whose check_support passed and that then raises
    cudnnGraphNotSupportedError is the contract break); a backend plan may still decline at finalize."""
    from cudnn.engines.engine_ids import is_python_engine

    rng_data_gen = torch.Generator(device="cuda").manual_seed(cfg.rng_data_seed)
    allocs, tensors, max_t_q, max_t_kv = allocate_tensors(cfg, rng_data_gen)
    try:
        graph, pack, _ = _declare_graph_under_test(cfg, tensors, cudnn_handle, max_t_q, max_t_kv)
        graph.validate()
        graph.build_operation_graph()
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        _apply_recipe(graph, recipe)
        graph.check_support()
        try:
            graph.build_plans()
        except NotImplementedError:
            return "declined"
        except cudnn.cudnnGraphNotSupportedError as e:
            if not is_python_engine(graph.get_engine_and_knobs_at_index(graph._plan_index)[0]):
                return "declined"
            return f"check_support passed, build_plans declined: {str(e)[:200]}"
        if not cfg.is_infer:
            _fill_forward_from_reference(cfg, tensors)
        if cfg.te_bind_natural:
            pack = _bind_as_te(cfg, pack, allocs)
        print(f"@@@@ every plan: running {name}", flush=True)
        try:
            execute_graph(graph, pack, allocs, tensors, cudnn_handle, request, label="Forward" if cfg.is_infer else "Backward")
        except ValueError as e:
            # A positive-only plan cannot see a runtime scale's sign at plan time; its execute refusal is the contract's decline.
            if _refuses_nonpositive_runtime_scale(cfg, e):
                return "declined"
            raise
        compute_and_compare_reference(cfg, allocs, tensors, request.config.getoption("--diffs"))
        return None
    except (pytest.fail.Exception, AssertionError) as e:
        return str(e)[:200]
    except Exception as e:  # noqa: BLE001  an untyped failure is a wrong plan
        return f"untyped {type(e).__name__}: {str(e)[:200]}"
    finally:
        cleanup_tensors(allocs)


class KnownIssue(NamedTuple):
    """A tracked defect, matched on the plan name and the failure text. `applies(cfg, cc)` predicts exactly the cases
    the defect breaks on this arch, so the table is strict both ways: a failure it does not predict fails the case,
    and a case it predicts that no longer fails also fails (remove the entry; pytest's strict XPASS).
    `or_fixed` also accepts a case where no matching plan fails."""

    ref: str
    plan: str
    failure: str
    applies: Callable
    or_fixed: bool = False


def _nonpositive_scale(cfg):
    return cfg.attn_scale_value is not None and cfg.attn_scale_value <= 0


_SM10X = ((10, 0), (10, 3))


def _backend_mis_serves_nonpositive_scale(cfg):
    """A runtime attn_scale <= 0 on a backend that computes it instead of refusing it (cuDNN 9.29 and earlier)."""
    from cudnn.sdpa.graph_analyzer import BACKEND_REJECTS_NONPOSITIVE_SCALE

    return _nonpositive_scale(cfg) and cudnn.backend_version() < BACKEND_REJECTS_NONPOSITIVE_SCALE


def _paged_window_nan(cfg, cc):
    """A served case of test_sdpa_paged_window_recycled_pages_*: the batch-invariant class is served on SM90, and on
    cc 10.0 / 10.3 below d256."""
    if not cfg.paged_nan_before_window:
        return False
    return not cfg.batch_invariant or cc == (9, 0) or (cc in _SM10X and cfg.d_qk != 256)


def _paged_tail_rows(cfg, cc):
    """A served case of test_sdpa_paged_window_recycled_pages_* with NaN in the unwritten rows past seq_len_kv inside
    the last live page, outside the batch-invariant class."""
    return _paged_window_nan(cfg, cc) and cfg.paged_nan_tail_rows and not cfg.batch_invariant


def _sm100_line(cc):
    return cc in _SM10X or cc == (10, 7)


KNOWN_ISSUES = [
    # The backend engines that load a page whole read the last live page's unwritten rows into P.V. One of them serves
    # every such case on the SM100 line; on the other archs a case without one passes.
    KnownIssue("#3194", r"^eng(10|11|18)_", r"mismatches", lambda cfg, cc: _sm100_line(cc) and _paged_tail_rows(cfg, cc)),
    KnownIssue("#3194", r"^eng(9|11)_", r"mismatches", lambda cfg, cc: not _sm100_line(cc) and _paged_tail_rows(cfg, cc), or_fixed=True),
    # Paged + left window: NaN in V pages wholly before the request's window leaks through P = 0 in P.V. Fixed backends
    # do not read those pages, and no version tells them apart: TEMPORARY, accept either outcome until every tested
    # backend carries the fix, then drop this entry.
    KnownIssue("NVBug 7201599", r"^eng\d+_", r"mismatches", lambda cfg, cc: _paged_window_nan(cfg, cc) and not cfg.batch_invariant, or_fixed=True),
    # The unwritten rows past seq_len_kv inside the last live page are promised by the batch-invariant class only;
    # these SM100-line rows still read them into P.V.
    KnownIssue(
        "#3194",
        r"^sdpa_fwd_sm10[07]_(d128_multi_q|d256_swap_ab|shared_swap_ab)",
        r"mismatches",
        lambda cfg, cc: (cc in _SM10X or cc == (10, 7)) and _paged_window_nan(cfg, cc) and cfg.paged_nan_tail_rows and not cfg.batch_invariant,
    ),
    # cuDNN backend before 9.30.0: runtime-compiled engines return NaN or wrong values for attn_scale <= 0 (eng8 is
    # correct). No backend engine serves the d512 backward these graphs use, so that cell never reaches it. From 9.30.0
    # the backend refuses the scale at execute, a decline.
    KnownIssue(
        "NVBug 7197634",
        r"^eng9_",
        r"mismatches",
        lambda cfg, cc: cc == (9, 0) and _backend_mis_serves_nonpositive_scale(cfg) and cfg.is_infer and not cfg.is_ragged,
    ),
    KnownIssue(
        "NVBug 7197634",
        r"^eng(5|7|10)_",
        r"mismatches",
        lambda cfg, cc: cc in _SM10X and _backend_mis_serves_nonpositive_scale(cfg) and (cfg.is_infer or cfg.d_qk <= 256),
    ),
    KnownIssue(
        "NVBug 7197634",
        r"^eng(10|17|18)_",
        r"mismatches",
        lambda cfg, cc: cc == (10, 7) and _backend_mis_serves_nonpositive_scale(cfg) and (cfg.is_infer or cfg.d_qk <= 256),
    ),
    # This forward leg ignores the bound THD offsets at head_dim 64.
    KnownIssue(
        "#3092",
        r"^sdpa_fwd_sm100_d128_multi_q",
        r"mismatches",
        lambda cfg, cc: cc == (10, 0) and cfg.is_infer and cfg.is_ragged and bool(cfg.ragged_origin_rows) and cfg.d_qk == 64,
    ),
]


def exec_sdpa_every_plan(cfg, request, cudnn_handle):
    """exec_sdpa over EVERY plan offered for the graph under test, not the first that builds: a wrong row behind a
    non-default plan is still a reachable row (autotuners and pins select it). Callers enable the opt-in FROST
    engines. Declines are fine; the case fails if any plan computes wrong values, writes outside the live rows or
    fails untyped, and is WAIVED when no plan serves it."""
    if request.config.option.dryrun:
        pytest.skip("dry run mode")
    validate_config(cfg)
    candidates, declined, wrong = _probe_plans(cfg, cudnn_handle)
    wrong = [(str(recipe), why) for recipe, why in wrong]
    served = []
    for recipe, name in candidates:
        outcome = _run_recipe(cfg, request, cudnn_handle, recipe, name)
        if outcome is None:
            served.append(name)
        elif outcome == "declined":
            declined.append(name)
        else:
            wrong.append((name, outcome))
    print(f"@@@@ every plan: served={served} declined={len(declined)} wrong={wrong}")
    cc = torch.cuda.get_device_capability()
    expected = [k for k in KNOWN_ISSUES if k.applies(cfg, cc)]
    known = {name: next((k for k in expected if re.search(k.plan, name) and re.search(k.failure, why)), None) for name, why in wrong}
    unknown = [(name, why) for name, why in wrong if known[name] is None]
    if unknown:
        pytest.fail(f"plans that mis-serve the graph: {unknown}", pytrace=False)
    fixed = sorted({k.ref for k in expected if k not in known.values() and not k.or_fixed})
    if fixed:
        pytest.fail(f"known issues no longer reproduce here, update their KNOWN_ISSUES entries: {fixed}", pytrace=False)
    if wrong:
        refs = sorted({k.ref for k in known.values()})
        pytest.xfail(f"known issues {refs}: {wrong}")
    if not served:
        reasons = sorted({str(reason)[:100] for reason in declined})
        pytest.skip(f"no plan serves the graph ({len(declined)} declined): {reasons[:6]}")
