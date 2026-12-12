# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Torch model of DeCo-style low-precision attention (operand preparation and test oracle).

Recipe of arXiv 2611.32035 (DeCo-Attention), written from the paper's description:
rotated Q/K are fake-quantized to NVFP4, the first-order rounding error is carried by
2 x rank extra channels so one NVFP4 QK product covers 128 + 2 x rank channels,
P is cast to E4M3 with its row sum taken from the same cast values, V is smoothed
by block means and cast to E4M3.

Inputs are BF16 [B, S, H, 128]; the result is FP32 [B, S, H, 128].
"""

import torch

HEAD_DIM = 128
FP4_BLOCK = 16
KV_BLOCK = 128
_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def hadamard_signs(device, seed=0):
    """Sign-randomized orthonormal Hadamard matrix [128, 128] (fixed seed)."""
    h = torch.ones(1, 1)
    while h.shape[0] < HEAD_DIM:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    signs = (torch.randint(0, 2, (HEAD_DIM,), generator=torch.Generator().manual_seed(seed)) * 2 - 1).float()
    return (h * signs[:, None] / HEAD_DIM**0.5).to(device)


def _round_e2m1(x):
    """Round-to-nearest-even onto the E2M1 grid; |x| <= 6 expected."""
    levels = torch.tensor(_E2M1_LEVELS, device=x.device, dtype=x.dtype)
    a = x.abs().clamp(max=6.0)
    mid = (levels[1:] + levels[:-1]) / 2
    idx = torch.bucketize(a, mid, right=False)
    # ties to even code: bucketize(right=False) sends a tie to the lower code; flip to the upper one when that code is even
    tie = torch.isin(a, mid)
    upper_even = (idx + 1) % 2 == 0
    idx = torch.where(tie & upper_even, idx + 1, idx)
    return torch.sign(x) * levels[idx]


def quantize_nvfp4(x):
    """NVFP4 codes along the last dim: (packed uint8 [..., n/2], UE4M3 scale bytes uint8 [..., n/16], dequantized FP32)."""
    shp = x.shape
    xb = x.float().reshape(*shp[:-1], shp[-1] // FP4_BLOCK, FP4_BLOCK)
    scale8 = (xb.abs().amax(-1, keepdim=True) / 6.0).clamp(min=2.0**-9).to(torch.float8_e4m3fn)
    scale = scale8.float()
    q = _round_e2m1(xb / scale)
    code = torch.bucketize(q.abs(), torch.tensor(_E2M1_LEVELS, device=x.device)).clamp(max=7).to(torch.uint8) | ((q < 0).to(torch.uint8) << 3)
    code = code.reshape(*shp[:-1], shp[-1])
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    return packed, scale8.reshape(*shp[:-1], shp[-1] // FP4_BLOCK).view(torch.uint8), (q * scale).reshape(shp)


def fake_quant_nvfp4(x):
    """NVFP4 round trip along the last dim: E2M1 values, one E4M3 scale per 16, local scales only."""
    shp = x.shape
    xb = x.float().reshape(*shp[:-1], shp[-1] // FP4_BLOCK, FP4_BLOCK)
    scale = (xb.abs().amax(-1, keepdim=True) / 6.0).clamp(min=2.0**-9).to(torch.float8_e4m3fn).float()
    return (_round_e2m1(xb / scale) * scale).reshape(shp)


def basis(qr, kr, rank=32, stride=256):
    """Top-`rank` eigenvectors of the Gram matrix of ~1/stride of the tokens: [B, H, 128, rank]."""
    rows = torch.arange(0, qr.shape[1], stride, device=qr.device)
    s = torch.cat([qr[:, rows], kr[:, rows]], 1).float().permute(0, 2, 1, 3)  # [B, H, 2m, 128]
    _, vecs = torch.linalg.eigh(s.transpose(-1, -2) @ s)
    return vecs[..., -rank:]


def prepare_qk(q, k, rank=32):
    """Q/K with compensation channels, fake-quantized to NVFP4 (FP32 storage): q_ext, k_ext [B, H, S, 128 + 2 rank]."""
    hmat = hadamard_signs(q.device)
    qr = q.float() @ hmat
    kr = k.float() @ hmat
    u = basis(qr, kr, rank)  # [B, H, 128, r]
    qr, kr = qr.permute(0, 2, 1, 3), kr.permute(0, 2, 1, 3)  # [B, H, S, 128]
    qq, kq = fake_quant_nvfp4(qr), fake_quant_nvfp4(kr)
    dq, dk = qr - qq, kr - kq
    q_ext = torch.cat([qq, fake_quant_nvfp4(dq @ u), fake_quant_nvfp4(qq @ u)], -1)
    k_ext = torch.cat([kq, fake_quant_nvfp4(kq @ u), fake_quant_nvfp4(dk @ u)], -1)
    return q_ext, k_ext


def prepare(q, k, v, rank=32):
    """NVFP4 operands of the QK (fake-quantized, FP32 storage) and the smoothed E4M3 V.

    Returns q_ext, k_ext [B, H, S, 128 + 2 rank], v_hat [B, H, S, 128] (E4M3 values, dequantized), v_mean [B, H, S/128, 128],
    v_scale (float).
    """
    q_ext, k_ext = prepare_qk(q, k, rank)
    vh = v.float().permute(0, 2, 1, 3)
    b, h, s, d = vh.shape
    vb = vh.reshape(b, h, s // KV_BLOCK, KV_BLOCK, d)
    mean = vb.mean(3)
    vs = vb - mean[:, :, :, None]
    v_scale = vs.abs().amax().item() / 448.0
    v_hat = (vs / v_scale).to(torch.float8_e4m3fn).float() * v_scale
    return q_ext, k_ext, v_hat.reshape(b, h, s, d), mean, v_scale


def attention(q, k, v, rank=32, p_bias_log2=8.0, q_tile=1024):
    """Emulated forward. Returns [B, S, H, 128] FP32."""
    q_ext, k_ext, v_hat, v_mean, _ = prepare(q, k, v, rank)
    b, h, s, _ = q_ext.shape
    out = torch.empty(b, h, s, HEAD_DIM, device=q.device, dtype=torch.float32)
    scale = HEAD_DIM**-0.5
    nblk = s // KV_BLOCK
    for i in range(0, s, q_tile):
        sc = (q_ext[:, :, i : i + q_tile] @ k_ext.transpose(-1, -2)) * scale
        m = sc.amax(-1, keepdim=True)
        p8 = (torch.exp(sc - m) * 2.0**p_bias_log2).to(torch.float8_e4m3fn).float()  # underflow below 2^-(9+bias) of the anchor
        l = p8.sum(-1, keepdim=True)
        acc = p8 @ v_hat[:, :, :] + (p8.reshape(b, h, -1, nblk, KV_BLOCK).sum(-1) @ v_mean)
        out[:, :, i : i + q_tile] = acc / l
    return out.permute(0, 2, 1, 3)
