# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeCo attention (experimental): numerics against a model of its own operands, and input validation."""

import math
import subprocess
import sys

import pytest
import torch

D = 128
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def supported_gpu():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3))


needs_gpu = pytest.mark.skipif(not supported_gpu(), reason="DeCo attention needs SM100 or SM103")


def make_qkv(b, s, h, dist="randn", seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = (torch.randn(b, s, h, D, device="cuda", generator=g) for _ in range(3))
    if dist == "outlier":
        ch = torch.randperm(D, generator=torch.Generator().manual_seed(seed))[:4].cuda()
        q[..., ch] *= 10
        k[..., ch] *= 10
    return tuple(t.to(torch.bfloat16) for t in (q, k, v))


def prepared(b, s, h, dist="randn", seed=0):
    from cudnn.ops import deco_attention_prepare_forward

    p = deco_attention_prepare_forward(*make_qkv(b, s, h, dist, seed))
    return dict(zip(p.keys(), p))


def dequant_qk(packed, sf):
    """FP32 values of the 192 NVFP4 channels (undoes the E2M1 packing and the F8_128x4 scale order)."""
    b, h, s, _ = packed.shape
    scale = sf.reshape(b, h, s // 128, 3, 32, 4, 4).permute(0, 1, 2, 5, 4, 3, 6).reshape(b, h, s, 12)
    scale = scale.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
    by = packed[..., :96]
    codes = torch.stack([by & 15, by >> 4], -1).reshape(b, h, s, 192).long()
    levels = torch.tensor(_E2M1, device=packed.device)
    return levels[codes & 7] * torch.where(codes >= 8, -1.0, 1.0) * scale


def model(p):
    """FP32 attention over the dequantized operands, [B, S, H, 128]; Q' carries the softmax scale and log2(e)."""
    qd, kd = dequant_qk(p["q_packed"], p["sf_q"]), dequant_qk(p["k_packed"], p["sf_k"])
    return (torch.softmax(qd @ kd.transpose(-1, -2) * math.log(2), -1) @ p["v_fp8"].float()).permute(0, 2, 1, 3)


def rel(x, y):
    return (torch.linalg.vector_norm(x.float() - y.float()) / torch.linalg.vector_norm(y.float())).item()


@needs_gpu
@pytest.mark.L0
@pytest.mark.parametrize("dist", ["randn", "outlier"])
def test_forward_matches_operand_model(dist):
    from cudnn.ops import deco_attention_forward

    p = prepared(1, 2048, 2, dist)
    o = deco_attention_forward(**p)["o"]
    assert o.dtype == torch.bfloat16 and tuple(o.shape) == (1, 2048, 2, D)
    assert torch.isfinite(o).all()
    # The kernel rounds P to E4M3 before PV; the model keeps it in FP32.
    assert rel(o, model(p)) < 0.05


@needs_gpu
@pytest.mark.L0
def test_forward_against_exact_attention():
    from cudnn.ops import deco_attention_forward, deco_attention_prepare_forward

    q, k, v = make_qkv(2, 1024, 2, seed=3)
    o = deco_attention_forward(*deco_attention_prepare_forward(q, k, v))["o"]
    qh, kh, vh = (t.permute(0, 2, 1, 3).float() for t in (q, k, v))
    exact = (torch.softmax(qh @ kh.transpose(-1, -2) * D**-0.5, -1) @ vh).permute(0, 2, 1, 3)
    # Approximate numerics: about 0.13 relative L2 on Gaussian inputs (TensorRT-LLM's DeCo kernel is at the same level).
    assert rel(o, exact) < 0.2


@needs_gpu
@pytest.mark.L0
def test_forward_into_out_and_stream():
    from cudnn.ops import deco_attention_forward

    p = prepared(1, 1024, 1)
    want = deco_attention_forward(**p)["o"]
    out = torch.empty_like(want)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        got = deco_attention_forward(**p, out=out, stream=side)["o"]
    torch.cuda.current_stream().wait_stream(side)
    assert got.data_ptr() == out.data_ptr()
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@needs_gpu
@pytest.mark.L1
def test_forward_long_sequence():
    from cudnn.ops import deco_attention_forward

    p = prepared(1, 16384, 2)
    o = deco_attention_forward(**p)["o"]
    assert rel(o, model(p)) < 0.05


@needs_gpu
@pytest.mark.L0
@pytest.mark.parametrize("seq", [1000, 128, 768])
def test_rejects_sequence_length(seq):
    from cudnn.ops import deco_attention_prepare_forward

    q = torch.zeros(1, seq, 1, D, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="S="):
        deco_attention_prepare_forward(q, q, q)


@needs_gpu
@pytest.mark.L0
def test_rejects_bad_operands():
    from cudnn.ops import deco_attention_forward, deco_attention_prepare_forward

    q = torch.zeros(1, 512, 1, D, dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError, match="BF16"):
        deco_attention_prepare_forward(q, q, q)
    p = prepared(1, 512, 1)
    with pytest.raises(ValueError, match="v_fp8"):
        deco_attention_forward(**{**p, "v_fp8": p["v_fp8"].view(torch.uint8)})
    with pytest.raises(ValueError, match="sf_k"):
        deco_attention_forward(**{**p, "sf_k": p["sf_k"][:, :, :256]})
    with pytest.raises(ValueError, match="out"):
        deco_attention_forward(**p, out=torch.empty(1, 1, 512, D, dtype=torch.bfloat16, device="cuda"))


def unaligned_copy(t):
    """A contiguous copy of ``t`` whose base address is one element past a 16-byte boundary."""
    buf = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
    u = buf[1:].view(t.shape)
    u.copy_(t)
    assert u.is_contiguous() and u.data_ptr() % 16
    return u


@needs_gpu
@pytest.mark.L0
@pytest.mark.parametrize("name", ["q_packed", "k_packed", "sf_q", "sf_k", "v_fp8", "out"])
def test_rejects_unaligned_operands(name):
    from cudnn.ops import deco_attention_forward

    p = prepared(1, 512, 1)
    want = deco_attention_forward(**p)["o"]
    args = dict(p, out=torch.empty_like(want))
    args[name] = unaligned_copy(args[name])
    with pytest.raises(ValueError, match=f"{name} must start on a 16-byte boundary"):
        deco_attention_forward(**args)
    # An aligned call with the same bytes still runs.
    torch.cuda.synchronize()
    assert torch.equal(deco_attention_forward(**p)["o"].view(torch.int16), want.view(torch.int16))


@pytest.mark.host_only_test
@pytest.mark.L0
@pytest.mark.parametrize("chunk", [0, -1, 2.0, True])
def test_rejects_heads_per_chunk(chunk):
    from cudnn.ops import deco_attention_prepare_forward

    q = torch.zeros(1, 512, 1, D, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="heads_per_chunk"):
        deco_attention_prepare_forward(q, q, q, heads_per_chunk=chunk)


@pytest.mark.host_only_test
@pytest.mark.L0
def test_old_dsl_declines_before_cute_import():
    script = """
import sys
import torch
from cudnn.frost import buffers
buffers.cutedsl_state = lambda: (True, ("nvidia-cutlass-dsl", "4.7.0"))
from cudnn.ops import deco_attention_forward, deco_attention_prepare_forward
q = torch.zeros(1, 512, 1, 128, dtype=torch.bfloat16)
u8 = lambda c: torch.zeros(1, 1, 512, c, dtype=torch.uint8)
calls = (
    lambda: deco_attention_prepare_forward(q, q, q),
    lambda: deco_attention_forward(u8(128), u8(128), u8(12), u8(12), torch.zeros(1, 1, 512, 128, dtype=torch.float8_e4m3fn)),
)
for call in calls:
    try:
        call()
    except ImportError as error:
        assert "found 4.7.0" in str(error), str(error)
    else:
        raise AssertionError("an unsupported DSL reached execution")
assert not any(m == "cutlass" or m.startswith("cutlass.") for m in sys.modules), "CuTe imported before the gate"
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.L0
@pytest.mark.skipif(not torch.cuda.is_available() or supported_gpu(), reason="needs a CUDA GPU other than SM100 / SM103")
def test_rejects_other_architectures():
    from cudnn.ops import deco_attention_prepare_forward

    q = torch.zeros(1, 512, 1, D, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(NotImplementedError, match="SM100 and SM103"):
        deco_attention_prepare_forward(q, q, q)
