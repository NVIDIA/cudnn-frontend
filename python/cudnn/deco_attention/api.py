# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""DeCo attention (experimental): non-causal attention over NVFP4 Q'K' with compensation channels and an FP8 PV.

``deco_attention_prepare_forward`` turns BF16 Q/K/V [B, S, H, 128] into the kernel operands;
``deco_attention_forward`` runs the attention on them and writes BF16 O [B, S, H, 128]. Numerics are approximate
(the DeCo recipe, arXiv 2611.32035); see docs/operations/attention/deco_attention.md.
"""

import math

import torch

from cudnn._tupledict import TupleDict
from cudnn.frost.buffers import cutedsl_requirement_error

from . import knobs, reference

HEAD_DIM = 128
QK_CHANNELS = 192  # 128 + 2 x rank 32 compensation channels
QK_ROW_BYTES = 128  # 96 bytes of E2M1 pairs, 128-byte pitch
SF_COLS = QK_CHANNELS // reference.FP4_BLOCK
Q_UNIT_ROWS = 256  # one CTA's Q rows; a (2, 1) cluster pairs two units of one head
ALIGN_BYTES = 16  # every operand and O base address: TMA descriptors and vector accesses


def _swizzle_128x4(sf):
    """F8_128x4 order of a scale matrix [..., R, C] (R % 128 == 0, C % 4 == 0)."""
    *lead, r, c = sf.shape
    n = len(lead)
    v = sf.reshape(*lead, r // 128, 4, 32, c // 4, 4).permute(*range(n), n, n + 3, n + 2, n + 1, n + 4)
    return v.contiguous().reshape(*lead, r, c)


def _check_device(t):
    # The DSL gate runs before anything imports CuTe (AGENTS.md Rule 7).
    err = cutedsl_requirement_error("deco_attention")
    if err:
        raise ImportError(err)
    if not t.is_cuda:
        raise ValueError("deco_attention: tensors must be on a CUDA device")
    cc = torch.cuda.get_device_capability(t.device)
    if cc not in knobs.DEFAULTS:
        raise NotImplementedError(f"deco_attention supports SM100 and SM103 (compute capability 10.0 / 10.3); got {cc[0]}.{cc[1]}")
    return cc


def _check_seq(s):
    if s % 128:
        raise ValueError(f"deco_attention: S={s} must be a multiple of 128")
    if (-(-s // Q_UNIT_ROWS)) % 2:
        raise ValueError(f"deco_attention: S={s} must give an even number of {Q_UNIT_ROWS}-row query units (ceil(S / 256) even)")


@torch.no_grad()
def deco_attention_prepare_forward(q, k, v, *, rank: int = 32, heads_per_chunk: int = 8) -> TupleDict:
    """Kernel operands from BF16 ``q``, ``k``, ``v`` [B, S, H, 128] (K/V heads equal Q heads).

    Q and K are rotated by a fixed sign-randomized Hadamard matrix and quantized to NVFP4; the first-order rounding
    error is carried by 2 x ``rank`` extra channels (top eigenvectors of a token sample's Gram matrix, per head), so
    one NVFP4 product covers 192 channels. The softmax scale and log2(e) are folded into Q'. V is cast to E4M3
    (saturating at +-448). Runs in PyTorch (not a fused kernel).

    Returns ``q_packed``, ``k_packed`` uint8 [B, H, S, 128] (96 bytes used per row), ``sf_q``, ``sf_k`` uint8
    [B, H, S, 12] (UE4M3 scale per 16 channels, F8_128x4 order per head), and ``v_fp8`` float8_e4m3fn [B, H, S, 128].
    """
    if rank != 32:
        raise ValueError("deco_attention_prepare_forward: rank must be 32")
    if isinstance(heads_per_chunk, bool) or not isinstance(heads_per_chunk, int) or heads_per_chunk < 1:
        raise ValueError(f"deco_attention_prepare_forward: heads_per_chunk must be a positive int; got {heads_per_chunk!r}")
    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.dtype != torch.bfloat16 or t.dim() != 4 or t.shape[-1] != HEAD_DIM:
            raise ValueError(f"deco_attention_prepare_forward: {name} must be BF16 [B, S, H, 128]; got {t.dtype} {tuple(t.shape)}")
    if not (q.shape == k.shape == v.shape):
        raise ValueError(f"deco_attention_prepare_forward: q, k, v shapes differ: {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}")
    if not (q.device == k.device == v.device):
        raise ValueError(f"deco_attention_prepare_forward: q, k, v are on different devices: {q.device} {k.device} {v.device}")
    _check_device(q)
    b, s, h, _ = q.shape
    _check_seq(s)
    dev = q.device
    q_packed = torch.zeros(b, h, s, QK_ROW_BYTES, dtype=torch.uint8, device=dev)
    k_packed = torch.zeros_like(q_packed)
    sf_q = torch.empty(b, h, s, SF_COLS, dtype=torch.uint8, device=dev)
    sf_k = torch.empty_like(sf_q)
    q_fold = HEAD_DIM**-0.5 * math.log2(math.e)
    for h0 in range(0, h, heads_per_chunk):
        hs = slice(h0, min(h, h0 + heads_per_chunk))
        q_ext, k_ext = reference.prepare_qk(q[:, :, hs], k[:, :, hs], rank)
        for ext, scale, packed, sf in ((q_ext, q_fold, q_packed, sf_q), (k_ext, 1.0, k_packed, sf_k)):
            codes, sfb, _ = reference.quantize_nvfp4(ext * scale)
            packed[:, hs, :, : QK_CHANNELS // 2] = codes
            sf[:, hs] = _swizzle_128x4(sfb.contiguous())
        del q_ext, k_ext
    v_fp8 = v.permute(0, 2, 1, 3).float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return TupleDict(q_packed=q_packed, k_packed=k_packed, sf_q=sf_q, sf_k=sf_k, v_fp8=v_fp8)


def deco_attention_forward(q_packed, k_packed, sf_q, sf_k, v_fp8, *, out=None, stream=None) -> TupleDict:
    """O = softmax(Q' K'^T) V over the operands of ``deco_attention_prepare_forward``; non-causal, H_q == H_kv.

    ``out`` (optional) is BF16 [B, S, H, 128], contiguous; otherwise it is allocated. ``stream`` defaults to the
    current torch stream of the operands' device. Returns ``o``.
    """
    if q_packed.dim() != 4:
        raise ValueError(f"deco_attention_forward: q_packed must be [B, H, S, 128]; got {tuple(q_packed.shape)}")
    b, h, s, _ = q_packed.shape
    expect = {
        "q_packed": (q_packed, torch.uint8, (b, h, s, QK_ROW_BYTES)),
        "k_packed": (k_packed, torch.uint8, (b, h, s, QK_ROW_BYTES)),
        "sf_q": (sf_q, torch.uint8, (b, h, s, SF_COLS)),
        "sf_k": (sf_k, torch.uint8, (b, h, s, SF_COLS)),
        "v_fp8": (v_fp8, torch.float8_e4m3fn, (b, h, s, HEAD_DIM)),
    }
    for name, (t, dt, shp) in expect.items():
        if t.dtype != dt or tuple(t.shape) != shp or not t.is_contiguous():
            raise ValueError(f"deco_attention_forward: {name} must be contiguous {dt} {shp}; got {t.dtype} {tuple(t.shape)}")
        if t.device != q_packed.device:
            raise ValueError(f"deco_attention_forward: {name} is on {t.device}, q_packed on {q_packed.device}")
    cc = _check_device(q_packed)
    _check_seq(s)
    if out is None:
        out = torch.empty(b, s, h, HEAD_DIM, dtype=torch.bfloat16, device=q_packed.device)
    elif out.dtype != torch.bfloat16 or tuple(out.shape) != (b, s, h, HEAD_DIM) or not out.is_contiguous() or out.device != q_packed.device:
        raise ValueError(f"deco_attention_forward: out must be contiguous BF16 {(b, s, h, HEAD_DIM)} on {q_packed.device}")
    for name, t in (*((n, e[0]) for n, e in expect.items()), ("out", out)):
        if t.data_ptr() % ALIGN_BYTES:
            raise ValueError(f"deco_attention_forward: {name} must start on a {ALIGN_BYTES}-byte boundary; got address {t.data_ptr():#x}")
    from cudnn._torch_stream import device_context, launch_stream

    from . import launch as _launch  # imports CuTe: only after the gate in _check_device

    scratch = torch.zeros(16, dtype=torch.float32, device=q_packed.device)
    with device_context(q_packed.device):
        fn = _launch.compiled(cc)
        st = launch_stream(stream, q_packed.device)
        _launch.launch(
            fn,
            q_packed.data_ptr(),
            k_packed.data_ptr(),
            v_fp8.data_ptr(),
            out.data_ptr(),
            sf_q.data_ptr(),
            sf_k.data_ptr(),
            scratch.data_ptr(),
            (b, h, s),
            (h * s * QK_ROW_BYTES, QK_ROW_BYTES, s * QK_ROW_BYTES),
            (h * s * HEAD_DIM, HEAD_DIM, s * HEAD_DIM),
            (s * h * HEAD_DIM, h * HEAD_DIM, HEAD_DIM),
            st.cuda_stream,
        )
        if stream is not None or st != torch.cuda.current_stream(q_packed.device):
            scratch.record_stream(st)
    return TupleDict(o=out)
