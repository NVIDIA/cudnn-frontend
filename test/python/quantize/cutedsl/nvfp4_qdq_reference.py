# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent bit-exact PyTorch reference and helpers for NVFP4 QDQ tests."""

from __future__ import annotations

import os
from contextlib import contextmanager

import torch

_FP32_MAX = 3.4028234663852886e38
_CANONICAL_QNAN_U32 = 0x7FC00000

ALL_QDQ_CONFIGS: tuple[dict, ...] = (
    {"use_4over6": False, "e4m3_max": 448, "error_mode": "MAE", "error_use_fast_math": False},
    *(
        {
            "use_4over6": True,
            "e4m3_max": e4m3_max,
            "error_mode": error_mode,
            "error_use_fast_math": fast_math,
        }
        for e4m3_max in (256, 448)
        for error_mode in ("MAE", "MSE")
        for fast_math in (False, True)
    ),
)

CORE_QDQ_CONFIGS: tuple[dict, ...] = (
    {"use_4over6": False, "e4m3_max": 448, "error_mode": "MAE", "error_use_fast_math": False},
    {"use_4over6": True, "e4m3_max": 256, "error_mode": "MAE", "error_use_fast_math": False},
    {"use_4over6": True, "e4m3_max": 256, "error_mode": "MSE", "error_use_fast_math": True},
    {"use_4over6": True, "e4m3_max": 448, "error_mode": "MSE", "error_use_fast_math": False},
    {"use_4over6": True, "e4m3_max": 448, "error_mode": "MAE", "error_use_fast_math": True},
)


def config_id(cfg: dict) -> str:
    if not cfg["use_4over6"]:
        return "std_e448"
    fm = "fp16err" if cfg["error_use_fast_math"] else "exact"
    return f"4o6_e{cfg['e4m3_max']}_{cfg['error_mode'].lower()}_{fm}"


def assert_bit_exact_half(actual: torch.Tensor, expected: torch.Tensor, label: str = "") -> None:
    """Assert zero-tolerance raw-bit equality on BF16/FP16 tensors (distinguishes -0.0 vs +0.0)."""
    assert actual.shape == expected.shape, f"{label}: shape mismatch {actual.shape} vs {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label}: dtype mismatch {actual.dtype} vs {expected.dtype}"
    assert actual.device == expected.device, f"{label}: device mismatch {actual.device} vs {expected.device}"
    a_bits = actual.contiguous().view(torch.uint16).reshape(-1)
    e_bits = expected.contiguous().view(torch.uint16).reshape(-1)
    diff = a_bits != e_bits
    num_diff = int(diff.sum().item())
    if num_diff != 0:
        idx = int(torch.nonzero(diff, as_tuple=False)[0].item())
        a_val = float(actual.reshape(-1)[idx].item())
        e_val = float(expected.reshape(-1)[idx].item())
        a_hex = int(a_bits[idx].item())
        e_hex = int(e_bits[idx].item())
        raise AssertionError(
            f"{label}: {num_diff}/{a_bits.numel()} elements differ bit-for-bit; "
            f"first mismatch at flat index {idx}: actual={a_val!r} (0x{a_hex:04x}) vs expected={e_val!r} (0x{e_hex:04x})"
        )


def assert_bit_exact_f32(actual: torch.Tensor, expected: torch.Tensor, label: str = "") -> None:
    """Assert zero-tolerance raw-bit equality on FP32 scalar/1-D tensors."""
    assert actual.shape == expected.shape, f"{label}: shape mismatch {actual.shape} vs {expected.shape}"
    assert actual.dtype == torch.float32 and expected.dtype == torch.float32, f"{label}: expected float32"
    assert actual.device == expected.device, f"{label}: device mismatch {actual.device} vs {expected.device}"
    a_bits = actual.contiguous().view(torch.int32).reshape(-1)
    e_bits = expected.contiguous().view(torch.int32).reshape(-1)
    if torch.isnan(expected).any():
        assert torch.equal(torch.isnan(actual), torch.isnan(expected)), f"{label}: NaN mask mismatch"
        nan_mask = torch.isnan(expected).reshape(-1)
        # Every NaN emitted by our kernel must be canonical quiet NaN 0x7FC00000.
        a_nan_u32 = a_bits[nan_mask]
        assert torch.all(a_nan_u32 == _CANONICAL_QNAN_U32), f"{label}: non-canonical NaN bits {[hex(int(v) & 0xFFFFFFFF) for v in a_nan_u32.tolist()]}"
        non_nan = ~nan_mask
        assert torch.equal(a_bits[non_nan], e_bits[non_nan]), f"{label}: non-NaN elements differ bit-for-bit"
        return
    if not torch.equal(a_bits, e_bits):
        diff = a_bits != e_bits
        idx = int(torch.nonzero(diff, as_tuple=False)[0].item())
        raise AssertionError(
            f"{label}: FP32 bits differ at index {idx}: "
            f"actual={float(actual.reshape(-1)[idx].item())!r} (0x{int(a_bits[idx].item()) & 0xFFFFFFFF:08x}) vs "
            f"expected={float(expected.reshape(-1)[idx].item())!r} (0x{int(e_bits[idx].item()) & 0xFFFFFFFF:08x})"
        )


def _cvt_f32_to_e4m3_f32(x: torch.Tensor) -> torch.Tensor:
    """Match ``cvt.rn.satfinite.e4m3x2.f32`` followed by exact widening to FP32."""
    cap = torch.tensor(448.0, dtype=torch.float32, device=x.device)
    # PTX satfinite saturates > 448 and +inf to 448.0; fmin matches PTX min.f32/satfinite on +inf.
    clamped = torch.fmin(x, cap)
    return clamped.to(torch.float8_e4m3fn).float()


def _cvt_f32_to_e2m1_f32(scaled: torch.Tensor) -> torch.Tensor:
    """Match ``cvt.rn.satfinite.e2m1x2.f32`` followed by exact widening to FP32, preserving -0.0."""
    mag = scaled.abs()
    q_mag = torch.full_like(mag, 6.0)
    q_mag = torch.where(mag <= 5.0, torch.tensor(4.0, dtype=torch.float32, device=scaled.device), q_mag)
    q_mag = torch.where(mag < 3.5, torch.tensor(3.0, dtype=torch.float32, device=scaled.device), q_mag)
    q_mag = torch.where(mag <= 2.5, torch.tensor(2.0, dtype=torch.float32, device=scaled.device), q_mag)
    q_mag = torch.where(mag < 1.75, torch.tensor(1.5, dtype=torch.float32, device=scaled.device), q_mag)
    q_mag = torch.where(mag <= 1.25, torch.tensor(1.0, dtype=torch.float32, device=scaled.device), q_mag)
    q_mag = torch.where(mag < 0.75, torch.tensor(0.5, dtype=torch.float32, device=scaled.device), q_mag)
    q_mag = torch.where(mag <= 0.25, torch.tensor(0.0, dtype=torch.float32, device=scaled.device), q_mag)
    return torch.copysign(q_mag, scaled)


def nvfp4_qdq_reference(
    x: torch.Tensor,
    amax: torch.Tensor,
    *,
    use_4over6: bool = False,
    e4m3_max: int = 448,
    error_mode: str = "MAE",
    error_use_fast_math: bool = False,
) -> torch.Tensor:
    """Independent bit-exact PyTorch reference for 1D 1x16 per-tensor NVFP4 QDQ."""
    device = x.device
    orig_shape = x.shape
    orig_dtype = x.dtype

    f32_max = torch.tensor(_FP32_MAX, dtype=torch.float32, device=device)
    one = torch.tensor(1.0, dtype=torch.float32, device=device)
    zero = torch.tensor(0.0, dtype=torch.float32, device=device)
    sixth = torch.tensor(1.0 / 6.0, dtype=torch.float32, device=device)
    six = torch.tensor(6.0, dtype=torch.float32, device=device)
    cap448 = torch.tensor(448.0, dtype=torch.float32, device=device)

    amax_f32 = amax.reshape(()).to(dtype=torch.float32, device=device)
    denom = torch.tensor(float(e4m3_max * 6), dtype=torch.float32, device=device)

    gs = torch.fmin(denom / amax_f32, f32_max)
    gs = torch.where((amax_f32 == zero) | (gs == zero), one, gs)
    gds = one / gs
    neg_gs = zero - gs

    blocks = x.float().reshape(-1, 16)
    block_amax = blocks.abs().amax(dim=-1)

    if not use_4over6:
        scale_mul = gs * sixth
        scale_hp = torch.where(block_amax == zero, zero, block_amax * scale_mul)
        scale_f32 = _cvt_f32_to_e4m3_f32(scale_hp)
        inv = torch.fmin(one / (scale_f32 * gds), f32_max)
        q = _cvt_f32_to_e2m1_f32(blocks * inv.unsqueeze(-1))
    else:
        scale6_hp = (block_amax / six) * gs
        scale4_hp = scale6_hp * torch.tensor(1.5, dtype=torch.float32, device=device)
        scale4_f32 = _cvt_f32_to_e4m3_f32(torch.fmin(scale4_hp, cap448))
        scale6_f32 = _cvt_f32_to_e4m3_f32(torch.fmin(scale6_hp, cap448))

        inv4 = torch.fmin(one / (scale4_f32 * gds), f32_max)
        inv6 = torch.fmin(one / (scale6_f32 * gds), f32_max)
        q4 = _cvt_f32_to_e2m1_f32(blocks * inv4.unsqueeze(-1))
        q6 = _cvt_f32_to_e2m1_f32(blocks * inv6.unsqueeze(-1))

        is_mse = error_mode.strip().upper() == "MSE"
        err4 = torch.zeros_like(block_amax)
        err6 = torch.zeros_like(block_amax)

        if error_use_fast_math:
            neg_orig = blocks * neg_gs
            c4 = (q4.to(torch.float16) * scale4_f32.to(torch.float16).unsqueeze(-1)).float()
            c6 = (q6.to(torch.float16) * scale6_f32.to(torch.float16).unsqueeze(-1)).float()
            d4 = c4 + neg_orig
            d6 = c6 + neg_orig
            t4 = (d4 * d4) if is_mse else d4.abs()
            t6 = (d6 * d6) if is_mse else d6.abs()
            # Sequential accumulation matching the kernel's exact FP32 RN summation order.
            for j in range(16):
                err4 = err4 + t4[:, j]
                err6 = err6 + t6[:, j]
        else:
            dq4 = ((q4 * scale4_f32.unsqueeze(-1)) * amax_f32) / denom
            dq6 = ((q6 * scale6_f32.unsqueeze(-1)) * amax_f32) / denom
            d4 = dq4 - blocks
            d6 = dq6 - blocks
            t4 = (d4 * d4) if is_mse else d4.abs()
            t6 = (d6 * d6) if is_mse else d6.abs()
            for j in range(16):
                err4 = err4 + t4[:, j]
                err6 = err6 + t6[:, j]

        pick4 = err4 < err6
        scale_f32 = torch.where(pick4, scale4_f32, scale6_f32)
        q = torch.where(pick4.unsqueeze(-1), q4, q6)

    inv_denom = torch.tensor(1.0 / float(6 * e4m3_max), dtype=torch.float32, device=device)
    final_scale = (scale_f32 * amax_f32) * inv_denom
    out = (q * final_scale.unsqueeze(-1)).to(orig_dtype)
    return out.reshape(orig_shape).contiguous()


def make_test_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    mode: str,
    device: torch.device,
    seed: int = 0,
) -> torch.Tensor:
    """Generate deterministic test tensors covering normal, boundary, signed-zero, max, and inf regimes."""
    numel = 1
    for dim in shape:
        numel *= dim
    g = torch.Generator(device="cpu").manual_seed(seed)

    if mode == "random":
        x = torch.randn(shape, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
        return x.contiguous()
    if mode == "zeros":
        # Alternate +0.0 and -0.0 to verify exact signed-zero bit preservation.
        bits = torch.where((torch.arange(numel) % 2) == 0, 0x0000, 0x8000).to(torch.uint16)
        return bits.view(dtype).reshape(shape).to(device=device).contiguous()
    if mode == "maxes":
        fmax = torch.finfo(dtype).max
        signs = torch.where(torch.randint(0, 2, (numel,), generator=g) == 0, 1.0, -1.0)
        scales = torch.tensor([1.0, 0.5, 0.25, 0.0], dtype=torch.float32)[torch.arange(numel) % 4]
        return (signs * scales * fmax).reshape(shape).to(device=device, dtype=dtype).contiguous()
    if mode == "infs":
        vals = torch.randn(numel, generator=g, dtype=torch.float32)
        vals[0::16] = float("inf")
        vals[5::16] = float("-inf")
        vals[15::16] = -0.0
        return vals.reshape(shape).to(device=device, dtype=dtype).contiguous()
    if mode == "boundary":
        info = torch.finfo(dtype)
        # Keep boundary inputs comfortably finite through (scale_f32 * amax) in FP32
        # (mode="maxes" explicitly covers +-finfo.max overflow behavior).
        safe_max = min(float(info.max) * 0.25, 1e30)
        mids = torch.tensor(
            [
                -6.0,
                -5.0,
                -3.5,
                -2.5,
                -1.75,
                -1.25,
                -0.75,
                -0.25,
                -0.0,
                0.0,
                0.25,
                0.75,
                1.25,
                1.75,
                2.5,
                3.5,
                5.0,
                6.0,
                info.smallest_normal,
                -info.smallest_normal,
                info.smallest_normal * 0.5,
                -info.smallest_normal * 0.5,
                safe_max,
                -safe_max,
            ],
            dtype=torch.float32,
        )
        base = mids[torch.arange(numel) % len(mids)].clone()
        # Multiply alternating 16-element blocks by wide exponent scales to exercise 4over6 tie/boundary choices.
        n_blocks = numel // 16
        exp_scales = torch.exp2(torch.randint(-10, 11, (n_blocks, 1), generator=g).float())
        blocks = (base.reshape(n_blocks, 16) * exp_scales).clamp(min=-safe_max, max=safe_max)
        # Force a few pure-signed-zero and single-outlier blocks.
        if n_blocks >= 3:
            blocks[0] = torch.where((torch.arange(16) % 2) == 0, 0.0, -0.0)
            blocks[1] = torch.randn(16, generator=g) * 0.01
            blocks[1, 7] = 123.5
            blocks[2] = torch.tensor([6.0, 5.0, 4.0, 3.5, 3.0, 2.5, 2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25, -0.0, 0.0])
        return blocks.reshape(shape).to(device=device, dtype=dtype).contiguous()
    raise ValueError(f"Unknown test tensor mode {mode!r}.")


@contextmanager
def _te_nvfp4_env(cfg: dict):
    keys = (
        "NVTE_USE_FAST_MATH",
        "NVTE_NVFP4_4OVER6",
        "NVTE_NVFP4_4OVER6_E4M3_USE_256",
        "NVTE_NVFP4_4OVER6_ERR_MODE",
        "NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH",
    )
    saved = {k: os.environ.get(k) for k in keys}
    try:
        os.environ["NVTE_USE_FAST_MATH"] = "0"
        os.environ["NVTE_NVFP4_4OVER6"] = "weights" if cfg["use_4over6"] else "none"
        os.environ["NVTE_NVFP4_4OVER6_E4M3_USE_256"] = "weights" if (cfg["use_4over6"] and cfg["e4m3_max"] == 256) else "none"
        os.environ["NVTE_NVFP4_4OVER6_ERR_MODE"] = cfg["error_mode"].upper()
        os.environ["NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH"] = "1" if cfg["error_use_fast_math"] else "0"
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def te_nvfp4_qdq_reference(x: torch.Tensor, cfg: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Transformer Engine 1D 1x16 per-tensor NVFP4 QDQ oracle.

    Matches https://github.com/NVIDIA/TransformerEngine/pull/2972 and
    https://github.com/NVIDIA/TransformerEngine/pull/3068.
    """
    import transformer_engine.pytorch as te

    m, n = x.shape
    padded_m = ((m + 15) // 16) * 16
    if padded_m == m:
        x_padded = x.contiguous()
    else:
        padding = torch.zeros((padded_m - m, n), dtype=x.dtype, device=x.device)
        x_padded = torch.cat((x.contiguous(), padding), dim=0)

    with _te_nvfp4_env(cfg):
        quantizer = te.NVFP4Quantizer(
            rowwise=True,
            columnwise=False,
            with_amax_reduction=False,
            with_rht=False,
            with_post_rht_amax=False,
            with_2d_quantization=False,
            stochastic_rounding=False,
            row_scaled_nvfp4=False,
            nvfp4_use_4over6=cfg["use_4over6"],
            nvfp4_e4m3_max=cfg["e4m3_max"],
            nvfp4_4over6_err_mode=cfg["error_mode"].upper(),
            with_random_sign_mask=False,
        )
        quantized = quantizer.quantize(x_padded)
        reference = quantized.dequantize(dtype=x.dtype)[:m, :n].contiguous()
        assert quantized._amax_rowwise is not None
        return reference, quantized._amax_rowwise.reshape(())
