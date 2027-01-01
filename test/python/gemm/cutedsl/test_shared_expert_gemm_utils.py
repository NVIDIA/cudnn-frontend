# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operands and references of the shared-expert dense GEMM tests."""

import torch

GLU_BLOCK = 32
SF_VEC_SIZE = 32


def device_supported() -> bool:
    from cudnn.tensor_adapter import has_tcgen05

    return torch.cuda.is_available() and has_tcgen05(torch.cuda.get_device_capability()[0]) and torch.cuda.get_device_capability() in ((10, 0), (10, 7))


def swizzle_scales(scales: torch.Tensor) -> torch.Tensor:
    """Compact [rows, blocks] E8M0 bytes -> the kernel's SF atoms (rows padded to 128, blocks to 4), flat."""
    rows, blocks = scales.shape
    padded = torch.zeros((-(-rows // 128) * 128, -(-blocks // 4) * 4), dtype=torch.uint8, device=scales.device)
    padded[:rows, :blocks] = scales
    row_tiles, block_tiles = padded.shape[0] // 128, padded.shape[1] // 4
    atoms = padded.view(row_tiles, 4, 32, block_tiles, 4).permute(0, 3, 2, 1, 4)
    return atoms.contiguous().view(torch.float8_e8m0fnu).flatten()


def quantize(values: torch.Tensor, recipe: str):
    """float32 [rows, K] -> (data, SF atoms or None, dequantized float32)."""
    if recipe == "bf16":
        data = values.to(torch.bfloat16)
        return data, None, data.float()
    rows, k = values.shape
    blocks = values.view(rows, k // SF_VEC_SIZE, SF_VEC_SIZE)
    exponent = torch.ceil(torch.log2((blocks.abs().amax(-1) / 448.0).clamp_min(2.0**-100))).clamp(-127, 127)
    codes = (blocks / torch.exp2(exponent).unsqueeze(-1)).to(torch.float8_e4m3fn)
    dequantized = (codes.float() * torch.exp2(exponent).unsqueeze(-1)).view(rows, k)
    return codes.view(rows, k), swizzle_scales((exponent + 127).to(torch.uint8)), dequantized


def make_operands(recipe: str, m: int, n: int, k: int, seed: int = 0):
    """(a, b, a_scales, b_scales, a_dequantized, b_dequantized) on the GPU: K-major A [M, K] and B [N, K]."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    draw = lambda rows: torch.randn((rows, k), device="cuda", generator=generator) * 0.5
    a, a_scales, a_ref = quantize(draw(m), recipe)
    b, b_scales, b_ref = quantize(draw(n), recipe)
    return a, b, a_scales, b_scales, a_ref, b_ref


def glu_blocks(h: torch.Tensor):
    """[M, 2I] in gate | up blocks of 32 columns -> (gate [M, I], up [M, I])."""
    m, columns = h.shape
    blocks = h.view(m, columns // (2 * GLU_BLOCK), 2, GLU_BLOCK)
    return blocks[:, :, 0].reshape(m, -1), blocks[:, :, 1].reshape(m, -1)


def interleave(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    m, i = gate.shape
    return torch.stack((gate.view(m, i // GLU_BLOCK, GLU_BLOCK), up.view(m, i // GLU_BLOCK, GLU_BLOCK)), dim=2).reshape(m, 2 * i)


def swiglu_reference(h: torch.Tensor) -> torch.Tensor:
    gate, up = glu_blocks(h)
    return torch.nn.functional.silu(gate) * up


def dswiglu_reference(d_act: torch.Tensor, h: torch.Tensor):
    """(dH [M, 2I], act [M, I]) in float32."""
    gate, up = glu_blocks(h)
    sigmoid = torch.sigmoid(gate)
    silu = gate * sigmoid
    d_gate = d_act * up * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    return interleave(d_gate, d_act * silu), silu * up


def assert_close(got: torch.Tensor, reference: torch.Tensor, what: str):
    """BF16 output against a float32 reference: relative to the reference's scale."""
    scale = float(reference.abs().mean())
    error = (got.float() - reference).abs()
    assert bool(error.max() <= 0.03 * float(reference.abs().max()) + 1e-3 * scale), f"{what}: max error {float(error.max()):.4g}, scale {scale:.4g}"
    assert float(error.mean()) <= 0.01 * scale + 1e-6, f"{what}: mean error {float(error.mean()):.4g}, scale {scale:.4g}"
