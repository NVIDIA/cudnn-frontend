# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM100/SM103 NVFP4 Q/K + Sage FP8 P/V blk128 forward tests.

Covers public lazy exports, CuTe DSL version gating, the pure CuTe DSL NVFP4/Sage-V
quantizer, numerical accuracy against both dequantized and BF16 FP32 references across
dynamic shapes, variable counts, block_sizes ranks 1-3, split-KV, CUDA Graph capture and
replay without host sync, and replay / quantized batch-invariance determinism.
"""

import importlib
import math
import sys

import pytest
import torch

from block_sparse_attention.cutedsl.bsa_reference import assert_fp8_quantization_matches_fp32
from block_sparse_attention.cutedsl.bsa_utils import cuda_graph, import_bsa, no_host_sync

pytestmark = [pytest.mark.gpu_exclusive, pytest.mark.xdist_group(name="gpu_exclusive")]

_E2M1_MAX = 6.0
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@pytest.fixture
def require_sm100_nvfp4():
    import_bsa(archs=(100, 103), min_cutedsl=(4, 8, 0), reason="NVFP4 blk128 requires SM100/SM103 and CuTe DSL >= 4.8.0")


def _quantize_nvfp4(q, k, v):
    quant_mod = importlib.import_module("cudnn.block_sparse_attention._nvfp4_quant")
    return quant_mod._quantize_nvfp4_qk_sage_v_bhsd(q, k, v)


def _bsa_nvfp4_fwd(q4, k4, v8, q_sf, k_sf, v_scale, index, topk, scale=None, *, block_sizes=None, q2k_block_nums=None, kv_splits=1):
    interface = importlib.import_module("cudnn.block_sparse_attention._interface")
    return interface._bsa_attn_fwd_sm100_nvfp4_blk128(q4, k4, v8, q_sf, k_sf, v_scale, index, topk, scale, block_sizes, q2k_block_nums, kv_splits)


def _round_to_e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    midpoints = torch.tensor(_E2M1_MIDPOINTS, device=x.device, dtype=torch.float32)
    magnitude = x.abs()
    down = torch.bucketize(magnitude, midpoints, right=False)
    up = torch.bucketize(magnitude, midpoints, right=True)
    code = torch.where(down == up, down, torch.where(down % 2 == 0, down, up))
    sign = (x < 0) & (code != 0)
    return (code | (sign.to(code.dtype) << 3)).to(torch.uint8)


def _pack_sf_sm100_reference(scale_rows: torch.Tensor) -> torch.Tensor:
    """Reorder row-major [B, H, num_blocks * 128, 8] E4M3 scales into SM100 BlockScaledBasicChunk [B, H, num_blocks, 1024]."""
    batch, heads, padded_seq, groups = scale_rows.shape
    assert padded_seq % 128 == 0 and groups == 8
    num_blocks = padded_seq // 128
    # (B, H, num_blocks, 4, 32, 2, 4) -> (B, H, num_blocks, 2, 32, 4, 4)
    # within = (g // 4) * 512 + (r % 32) * 16 + (r // 32) * 4 + (g % 4)
    blocks = scale_rows.view(batch, heads, num_blocks, 4, 32, 2, 4)
    return blocks.permute(0, 1, 2, 5, 4, 3, 6).contiguous().view(batch, heads, num_blocks, 1024)


def _unpack_sf_sm100(sf_sm100: torch.Tensor, seqlen: int) -> torch.Tensor:
    """Inverse of _pack_sf_sm100_reference, sliced back to [B, H, seqlen, 8]."""
    batch, heads, num_blocks, block_bytes = sf_sm100.shape
    assert block_bytes == 1024
    rows = sf_sm100.view(batch, heads, num_blocks, 2, 32, 4, 4).permute(0, 1, 2, 5, 4, 3, 6).contiguous()
    return rows.view(batch, heads, num_blocks * 128, 8)[..., :seqlen, :]


def _quantize_nvfp4_reference(x: torch.Tensor, *, smooth: bool = False):
    batch, heads, seqlen, dim = x.shape
    xf = x.float()
    if smooth:
        xf = xf - xf.mean(dim=-2, keepdim=True)
    groups = xf.view(batch, heads, seqlen, dim // 16, 16)
    scale = (groups.abs().amax(dim=-1) / _E2M1_MAX).clamp(max=448.0).to(torch.float8_e4m3fn)
    scale_f = scale.float()
    scaled = groups / torch.where(scale_f > 0, scale_f, 1.0)[..., None]
    codes = _round_to_e2m1_codes(scaled.clamp(-_E2M1_MAX, _E2M1_MAX)).view(batch, heads, seqlen, dim)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    padded_seq = math.ceil(seqlen / 128) * 128
    padded_scale = torch.zeros((batch, heads, padded_seq, dim // 16), dtype=torch.float8_e4m3fn, device=x.device)
    padded_scale[:, :, :seqlen] = scale
    return packed, _pack_sf_sm100_reference(padded_scale)


def _dequantize_nvfp4(packed: torch.Tensor, sf_sm100: torch.Tensor) -> torch.Tensor:
    seqlen = packed.shape[2]
    values = torch.tensor(_E2M1_VALUES, device=packed.device, dtype=torch.float32)
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2).long()
    decoded = values[codes & 0x7] * torch.where(codes >= 8, -1.0, 1.0)
    scales = _unpack_sf_sm100(sf_sm100, seqlen).float().repeat_interleave(16, dim=-1)
    return decoded * scales


def _dequantize_all(quantized):
    q4, k4, v8, q_sf, k_sf, v_scale = quantized
    heads = v_scale.shape[0]
    q_dq = _dequantize_nvfp4(q4, q_sf)
    k_dq = _dequantize_nvfp4(k4, k_sf)
    v_dq = v8.float() * v_scale.reshape(1, heads, 1, 128)
    return q_dq, k_dq, v_dq


def _make_inputs(batch, heads, sq, sk, *, gain=0.5):
    return tuple((torch.randn(batch, heads, seq, 128, device="cuda") * gain).bfloat16() for seq in (sq, sk, sk))


def _make_metadata(batch, heads, sq, sk, topk, *, variable=False, sizes_mode=0):
    nq, nk = math.ceil(sq / 128), math.ceil(sk / 128)
    index = torch.stack([torch.randperm(nk)[:topk] for _ in range(batch * heads * nq)]).reshape(batch, heads, nq, topk).to(device="cuda", dtype=torch.int32)
    nums = None
    if variable:
        nums = (torch.arange(batch * heads * nq) % (topk + 1)).reshape(batch, heads, nq).to(device="cuda", dtype=torch.int32)
        inactive = torch.arange(topk, device="cuda") >= nums[..., None]
        index.masked_fill_(inactive, 0x3FFFFFFF)
    sizes = None
    if sizes_mode:
        shape = {1: (nk,), 2: (batch, nk), 3: (batch, heads, nk)}[sizes_mode]
        sizes = torch.randint(1, 129, shape, device="cuda", dtype=torch.int32)
        sizes[..., -1].clamp_(max=sk - (nk - 1) * 128)
    return index, nums, sizes


def _sparse_reference(q, k, v, index, topk, nums=None, sizes=None, scale=None):
    batch, heads, sq, dim = q.shape
    sk = k.shape[2]
    scale = dim**-0.5 if scale is None else scale
    out = torch.empty((batch, heads, sq, dim), device=q.device, dtype=torch.float32)
    offsets = torch.arange(128, device=q.device)
    for qb in range(index.shape[2]):
        blocks = index[:, :, qb].long()
        count = topk if nums is None else nums[:, :, qb, None]
        live = torch.arange(blocks.shape[-1], device=q.device) < count
        blocks = blocks.masked_fill(~live, 0)
        tokens = blocks[..., None] * 128 + offsets
        valid = live[..., None] & (tokens < sk)
        if sizes is not None:
            if sizes.ndim == 1:
                extent = sizes[blocks]
            elif sizes.ndim == 2:
                extent = sizes[torch.arange(batch, device=q.device)[:, None, None], blocks]
            else:
                extent = sizes.gather(2, blocks)
            valid = valid & (offsets < extent[..., None])
        tokens = tokens.clamp(0, sk - 1).flatten(-2)
        gather = tokens[..., None].expand(-1, -1, -1, dim)
        kt = k.gather(2, gather).float()
        vt = v.gather(2, gather).float()
        begin, end = qb * 128, min((qb + 1) * 128, sq)
        scores = (q[:, :, begin:end].float() @ kt.transpose(-1, -2)) * scale
        scores.masked_fill_(~valid.flatten(-2).unsqueeze(-2), -torch.inf)
        probs = torch.softmax(scores, dim=-1).nan_to_num()
        out[:, :, begin:end] = probs @ vt
    return out


def _assert_accuracy(out, ref, *, relative=0.029, absolute=0.15):
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    error = (out.float() - ref.float()).abs()
    rel = (error.mean() / ref.abs().mean().clamp_min(1e-8)).item()
    maximum = error.max().item()
    assert maximum < absolute, f"max absolute error {maximum} >= {absolute}"
    assert rel < relative, f"mean relative error {rel} >= {relative}"
    return rel, maximum


def _raw_bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


# ---- Public exports & gating (host-runnable)


@pytest.mark.L0
def test_nvfp4_public_exports_do_not_eagerly_import_quantizer():
    private_module = "cudnn.block_sparse_attention._nvfp4_quant"
    sys.modules.pop(private_module, None)

    import cudnn

    ops = importlib.import_module("cudnn.ops")
    package = importlib.import_module("cudnn.block_sparse_attention")
    assert cudnn.block_sparse_attention_nvfp4_forward is package.block_sparse_attention_nvfp4_forward
    assert cudnn.BSA.block_sparse_attention_nvfp4_forward is package.block_sparse_attention_nvfp4_forward
    assert ops.block_sparse_attention_nvfp4_forward is package.block_sparse_attention_nvfp4_forward
    assert not hasattr(cudnn, "_quantize_nvfp4_qk_sage_v_bhsd")
    assert private_module not in sys.modules


@pytest.mark.L0
@pytest.mark.parametrize("version", ("4.6.2", "4.7.1"))
def test_nvfp4_blk128_dsl_gate_precedes_quantizer_import(monkeypatch, version):
    import_bsa(feature="NVFP4 DSL gate test")
    interface = importlib.import_module("cudnn.block_sparse_attention._interface")
    private_module = "cudnn.block_sparse_attention._nvfp4_quant"
    sys.modules.pop(private_module, None)
    monkeypatch.setattr(interface.cutlass, "__version__", version)

    with pytest.raises(RuntimeError, match=r"nvidia-cutlass-dsl>=4\.8\.0"):
        interface.bsa_nvfp4_blk128_fwd(object(), object(), object(), object(), 1)
    assert private_module not in sys.modules


@pytest.mark.L0
@pytest.mark.usefixtures("require_sm100_nvfp4")
def test_nvfp4_public_api_validation():
    import cudnn

    block_sparse_attention_nvfp4_forward = cudnn.block_sparse_attention_nvfp4_forward

    q, k, v = _make_inputs(1, 1, 128, 128)
    index = torch.zeros((1, 1, 1, 1), device="cuda", dtype=torch.int32)

    with pytest.raises(ValueError, match="sparse_block_size"):
        block_sparse_attention_nvfp4_forward(q, k, v, index, 1, sparse_block_size=64)
    with pytest.raises(ValueError, match="softmax_scale"):
        block_sparse_attention_nvfp4_forward(q, k, v, index, 1, softmax_scale=0.0)
    with pytest.raises(ValueError, match="softmax_scale"):
        block_sparse_attention_nvfp4_forward(q, k, v, index, 1, softmax_scale=float("nan"))
    with pytest.raises(ValueError, match="kv_splits"):
        block_sparse_attention_nvfp4_forward(q, k, v, index, 1, kv_splits=0)


# ---- Quantizer tests


@pytest.mark.L0
@pytest.mark.usefixtures("require_sm100_nvfp4")
@pytest.mark.parametrize(
    "batch, heads, sq, sk",
    [
        (1, 1, 1, 1),
        (1, 4, 128, 192),
        (2, 3, 129, 385),
        (2, 2, 257, 641),
    ],
)
def test_sm100_nvfp4_quantizer_matches_reference(batch, heads, sq, sk):
    torch.manual_seed(20261203 + sq + sk)
    q, k, v = _make_inputs(batch, heads, sq, sk, gain=0.75)

    q4, k4, v8, q_sf, k_sf, v_scale = _quantize_nvfp4(q, k, v)
    torch.cuda.synchronize()

    assert all(t.is_contiguous() for t in (q4, k4, v8, q_sf, k_sf, v_scale))
    assert q4.shape == (batch, heads, sq, 64) and q4.dtype == torch.uint8
    assert k4.shape == (batch, heads, sk, 64) and k4.dtype == torch.uint8
    assert v8.shape == (batch, heads, sk, 128) and v8.dtype == torch.float8_e4m3fn
    assert q_sf.shape == (batch, heads, math.ceil(sq / 128), 1024) and q_sf.dtype == torch.float8_e4m3fn
    assert k_sf.shape == (batch, heads, math.ceil(sk / 128), 1024) and k_sf.dtype == torch.float8_e4m3fn
    assert v_scale.shape == (heads, 128) and v_scale.dtype == torch.float32

    exp_q4, exp_q_sf = _quantize_nvfp4_reference(q, smooth=False)
    assert torch.equal(q4, exp_q4)
    assert torch.equal(q_sf.view(torch.uint8), exp_q_sf.view(torch.uint8))

    # Padded scale rows past seqlen must be zero-filled.
    if sq % 128:
        q_sf_rows = _unpack_sf_sm100(q_sf, math.ceil(sq / 128) * 128)
        assert torch.count_nonzero(q_sf_rows[..., sq:, :].view(torch.uint8)) == 0
    if sk % 128:
        k_sf_rows = _unpack_sf_sm100(k_sf, math.ceil(sk / 128) * 128)
        assert torch.count_nonzero(k_sf_rows[..., sk:, :].view(torch.uint8)) == 0

    # K is mean-centered in deterministic chunked order; dequantized values match the FP32 reference closely.
    exp_k4, exp_k_sf = _quantize_nvfp4_reference(k, smooth=True)
    k_dq = _dequantize_nvfp4(k4, k_sf)
    exp_k_dq = _dequantize_nvfp4(exp_k4, exp_k_sf)
    k_diff = (k_dq - exp_k_dq).abs()
    assert (k_diff > 0).float().mean().item() < 1e-3
    assert k_diff.mean().item() < 1e-4

    # V matches the Sage FP8 recipe bit-for-bit (allowing 1 ULP on exact midpoints).
    exp_v_scale = v.abs().float().amax(dim=(0, 2)).clamp_min(1.0e-3) / 448.0
    assert torch.equal(v_scale, exp_v_scale)
    assert_fp8_quantization_matches_fp32(v8, v.float() * exp_v_scale.reciprocal()[None, :, None, :])


# ---- Kernel accuracy & metadata tests


@pytest.mark.L0
@pytest.mark.usefixtures("require_sm100_nvfp4")
@pytest.mark.parametrize("sizes_mode, topk", [(1, 1), (2, 2), (3, 1)])
def test_sm100_nvfp4_provided_extent_respects_physical_tail(sizes_mode, topk):
    """Provided block_sizes cannot make out-of-range tail tokens participate in softmax."""
    q = torch.zeros(1, 1, 64, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(1, 1, 129, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.ones(1, 1, 129, 128, device="cuda", dtype=torch.bfloat16)
    v[:, :, 128] = -2.0
    index = torch.tensor([[[[1, 0][:topk]]]], device="cuda", dtype=torch.int32)
    sizes = torch.full({1: (2,), 2: (1, 2), 3: (1, 1, 2)}[sizes_mode], 128, device="cuda", dtype=torch.int32)
    out = _bsa_nvfp4_fwd(*_quantize_nvfp4(q, k, v), index, topk, block_sizes=sizes)
    ref = _sparse_reference(q, k, v, index, topk, sizes=sizes)
    _assert_accuracy(out, ref)


_SPLITS = (1, 2, 4, 8)
_L0_SPLIT_CASES = ((1, 0), (2, 2), (4, 1), (8, 3))


@pytest.mark.usefixtures("require_sm100_nvfp4")
@pytest.mark.parametrize(
    "kv_splits, sizes_mode, variable",
    [
        pytest.param(
            kv_splits,
            sizes_mode,
            (i + sizes_mode) % 2 == 1,
            marks=pytest.mark.L0 if (kv_splits, sizes_mode) in _L0_SPLIT_CASES else pytest.mark.L1,
        )
        for i, kv_splits in enumerate(_SPLITS)
        for sizes_mode in (0, 1, 2, 3)
    ],
)
def test_sm100_nvfp4_dynamic_metadata_and_splits(kv_splits, sizes_mode, variable):
    """One compiled variant per (splits, block_sizes rank, count mode) serves dynamic shapes, tails, odd topk, and empty rows."""
    torch.manual_seed(4700 + sizes_mode)
    for batch, heads, sq, sk, topk in [
        (1, 1, 1, 1, 1),
        (2, 3, 129, 641, 5),
        (1, 5, 257, 259, 3),
        (3, 1, 63, 145, 1),
        (2, 3, 257, 913, 7),
        (1, 2, 389, 1153, 9),
    ]:
        q, k, v = _make_inputs(batch, heads, sq, sk, gain=0.5)
        index, nums, sizes = _make_metadata(batch, heads, sq, sk, topk, variable=variable, sizes_mode=sizes_mode)
        quantized = _quantize_nvfp4(q, k, v)
        kwargs = dict(kv_splits=kv_splits, block_sizes=sizes, q2k_block_nums=nums)

        out = _bsa_nvfp4_fwd(*quantized, index, topk, **kwargs)
        dq_ref = _sparse_reference(*_dequantize_all(quantized), index, topk, nums, sizes)
        _assert_accuracy(out, dq_ref)

        bf16_ref = _sparse_reference(q, k, v, index, topk, nums, sizes)
        _assert_accuracy(out, bf16_ref, relative=0.22, absolute=0.55)

        repeated = _bsa_nvfp4_fwd(*quantized, index, topk, **kwargs)
        assert torch.equal(_raw_bytes(out), _raw_bytes(repeated))

        if nums is not None:
            empty = nums.repeat_interleave(128, dim=-1)[..., :sq] == 0
            assert torch.count_nonzero(out[empty]) == 0

        replacement = list(quantized)
        replacement[2] = torch.zeros_like(quantized[2])
        zero = _bsa_nvfp4_fwd(*replacement, index, topk, **kwargs)
        assert torch.count_nonzero(zero) == 0


@pytest.mark.L0
@pytest.mark.usefixtures("require_sm100_nvfp4")
@pytest.mark.parametrize("kv_splits", [2, 3, 4, 8])
def test_sm100_nvfp4_split_rescaling_and_zero_extents(kv_splits):
    torch.manual_seed(4821)
    q, k, v = _make_inputs(1, 2, 257, 1665, gain=0.5)
    k[:, :, 0:512] *= 4
    q[:, :, 0:128] *= 2
    index, nums, sizes = _make_metadata(1, 2, 257, 1665, 13, variable=True, sizes_mode=3)
    nums.fill_(13)
    nums[0, 0, 0] = 0
    nums[0, 1, 1] = 1
    index.copy_(torch.arange(13, device="cuda", dtype=torch.int32))
    sizes[..., ::3] = 0
    sizes[0, 0].zero_()

    quantized = _quantize_nvfp4(q, k, v)
    out = _bsa_nvfp4_fwd(*quantized, index, 13, kv_splits=kv_splits, block_sizes=sizes, q2k_block_nums=nums)
    dq_ref = _sparse_reference(*_dequantize_all(quantized), index, 13, nums, sizes)
    _assert_accuracy(out, dq_ref)
    assert torch.count_nonzero(out[0, 0]) == 0
    repeated = _bsa_nvfp4_fwd(*quantized, index, 13, kv_splits=kv_splits, block_sizes=sizes, q2k_block_nums=nums)
    assert torch.equal(_raw_bytes(out), _raw_bytes(repeated))


@pytest.mark.L0
@pytest.mark.usefixtures("require_sm100_nvfp4")
@pytest.mark.parametrize("splits", [1, 3])
def test_sm100_nvfp4_public_cache_reuse_and_graph(monkeypatch, splits):
    """Public API reuses compiled quantizer and attention kernels across shapes, runs with zero host sync, and supports CUDA Graph capture/replay."""
    import cudnn

    block_sparse_attention_nvfp4_forward = cudnn.block_sparse_attention_nvfp4_forward
    _interface = importlib.import_module("cudnn.block_sparse_attention._interface")
    _nvfp4_quant = importlib.import_module("cudnn.block_sparse_attention._nvfp4_quant")

    torch.manual_seed(4901 + splits)
    cases = []
    for b, h, sq, sk, topk in [(1, 1, 129, 259, 3), (2, 3, 257, 641, 5)]:
        q, k, v = _make_inputs(b, h, sq, sk, gain=0.5)
        index, nums, sizes = _make_metadata(b, h, sq, sk, topk, variable=True, sizes_mode=3)
        cases.append((q, k, v, index, nums, sizes, topk))

    def run(case):
        q, k, v, index, nums, sizes, topk = case
        return block_sparse_attention_nvfp4_forward(q, k, v, index, topk, sizes, nums, sparse_block_size=128, kv_splits=splits)["o_tensor"]

    _nvfp4_quant._quantize_nvfp4_qk_sage_v_bhsd.compile_cache.clear()
    _interface._bsa_attn_fwd_sm100_nvfp4_blk128.compile_cache.clear()
    run(cases[0])
    quant_cache_size = len(_nvfp4_quant._quantize_nvfp4_qk_sage_v_bhsd.compile_cache)
    kernel_cache_size = len(_interface._bsa_attn_fwd_sm100_nvfp4_blk128.compile_cache)

    def no_compile(*args, **kwargs):
        pytest.fail("warmed calls recompiled")

    monkeypatch.setattr(_interface.cute, "compile", no_compile)
    monkeypatch.setattr(_nvfp4_quant.cute, "compile", no_compile)
    for case in cases:
        actual = run(case)
        q, k, v, index, nums, sizes, topk = case
        _assert_accuracy(actual, _sparse_reference(q, k, v, index, topk, nums, sizes), relative=0.22, absolute=0.55)

    with cuda_graph() as graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with no_host_sync():
                run(cases[0])
            with torch.cuda.graph(graph, stream=stream):
                captured = run(cases[0])
        torch.cuda.current_stream().wait_stream(stream)
        graph.replay()
        expected = run(cases[0])
        assert torch.equal(_raw_bytes(captured), _raw_bytes(expected))

        # Mutating the captured input buffer must change the replayed output accordingly.
        cases[0][2].neg_()
        graph.replay()
        expected_neg = run(cases[0])
        assert torch.equal(_raw_bytes(captured), _raw_bytes(expected_neg))
        assert not torch.equal(_raw_bytes(captured), _raw_bytes(expected))

    assert len(_nvfp4_quant._quantize_nvfp4_qk_sage_v_bhsd.compile_cache) == quant_cache_size
    assert len(_interface._bsa_attn_fwd_sm100_nvfp4_blk128.compile_cache) == kernel_cache_size


# ---- L0 Determinism tests (Replay + quantized batch invariance)


def _side_stream_noise(side_stream: torch.cuda.Stream, a: torch.Tensor, b: torch.Tensor) -> None:
    with torch.cuda.stream(side_stream):
        for _ in range(4):
            _ = a @ b


@pytest.mark.L0
@pytest.mark.usefixtures("require_sm100_nvfp4")
@pytest.mark.parametrize(
    "name, shape, variable, sizes_mode, kv_splits",
    [
        ("fixed_full", (2, 4, 256, 1024, 4), False, 0, 1),
        ("var_partial", (2, 3, 257, 899, 5), True, 3, 1),
        ("split_kv", (2, 3, 257, 1025, 7), True, 2, 4),
        ("multi_wave", (2, 8, 2048, 2048, 8), False, 1, 1),
    ],
)
def test_sm100_nvfp4_public_replay_determinism(name, shape, variable, sizes_mode, kv_splits):
    """Public BF16 end-to-end API replays identically bit-for-bit across fresh allocations and concurrent CUDA work."""
    import cudnn

    block_sparse_attention_nvfp4_forward = cudnn.block_sparse_attention_nvfp4_forward

    batch, heads, sq, sk, topk = shape
    torch.manual_seed(5100 + sq + kv_splits)
    q0, k0, v0 = _make_inputs(batch, heads, sq, sk, gain=0.5)
    index0, nums0, sizes0 = _make_metadata(batch, heads, sq, sk, topk, variable=variable, sizes_mode=sizes_mode)

    # Warm compilation before timed/concurrent replay checks.
    baseline = block_sparse_attention_nvfp4_forward(q0, k0, v0, index0, topk, sizes0, nums0, sparse_block_size=128, kv_splits=kv_splits)["o_tensor"]
    ref = _sparse_reference(q0, k0, v0, index0, topk, nums0, sizes0)
    _assert_accuracy(baseline, ref, relative=0.22, absolute=0.55)
    baseline_bytes = _raw_bytes(baseline).clone()

    side_stream = torch.cuda.Stream()
    noise_a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
    noise_b = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)

    for _ in range(8):
        # Fresh input copies + fresh output allocation each launch under concurrent GPU work.
        q = q0.clone()
        k = k0.clone()
        v = v0.clone()
        index = index0.clone()
        nums = None if nums0 is None else nums0.clone()
        sizes = None if sizes0 is None else sizes0.clone()
        _side_stream_noise(side_stream, noise_a, noise_b)
        out = block_sparse_attention_nvfp4_forward(q, k, v, index, topk, sizes, nums, sparse_block_size=128, kv_splits=kv_splits)["o_tensor"]
        assert torch.equal(_raw_bytes(out), baseline_bytes), f"{name} replay diverged"
        assert torch.equal(q, q0) and torch.equal(k, k0) and torch.equal(v, v0)
    torch.cuda.synchronize()


@pytest.mark.L0
@pytest.mark.usefixtures("require_sm100_nvfp4")
@pytest.mark.parametrize("kv_splits", [1, 2])
def test_sm100_nvfp4_quantized_batch_invariance(kv_splits):
    """With fixed quantized payloads and logical scales, the SM100 NVFP4 attention kernel is bitwise batch-invariant.

    Note: the public BF16 wrapper computes a per-(head, channel) Sage V scale across the entire
    batch, so changing neighbor batch items changes ``v_scale`` and makes the public BF16 wrapper
    replay-only. Quantizing each sequence once and preserving its payload and scales isolates
    the attention kernel's own batch invariance.
    """
    torch.manual_seed(5200 + kv_splits)
    heads, sq, sk, topk = 3, 257, 769, 5

    # Quantize three distinct single-sequence samples independently; fix a common per-head v_scale.
    samples = []
    for i in range(3):
        qi, ki, vi = _make_inputs(1, heads, sq, sk, gain=0.4 + 0.2 * i)
        idx_i, nums_i, sizes_i = _make_metadata(1, heads, sq, sk, topk, variable=True, sizes_mode=3)
        q4_i, k4_i, v8_i, qsf_i, ksf_i, vsc_i = _quantize_nvfp4(qi, ki, vi)
        samples.append((q4_i, k4_i, v8_i, qsf_i, ksf_i, vsc_i, idx_i, nums_i, sizes_i))

    fixed_v_scale = samples[0][5].clone()

    def run_order(order, override_neighbor_v=False):
        q4 = torch.cat([samples[i][0] for i in order], dim=0).contiguous()
        k4 = torch.cat([samples[i][1] for i in order], dim=0).contiguous()
        v8 = torch.cat([samples[i][2] for i in order], dim=0).contiguous()
        if override_neighbor_v:
            # Perturb every batch item that is not sample 0.
            for pos, src in enumerate(order):
                if src != 0:
                    v8[pos].zero_()
        qsf = torch.cat([samples[i][3] for i in order], dim=0).contiguous()
        ksf = torch.cat([samples[i][4] for i in order], dim=0).contiguous()
        idx = torch.cat([samples[i][6] for i in order], dim=0).contiguous()
        nums = torch.cat([samples[i][7] for i in order], dim=0).contiguous()
        sizes = torch.cat([samples[i][8] for i in order], dim=0).contiguous()
        return _bsa_nvfp4_fwd(q4, k4, v8, qsf, ksf, fixed_v_scale, idx, topk, block_sizes=sizes, q2k_block_nums=nums, kv_splits=kv_splits)

    # Single-sample baseline for sample 0 (plus independent reference check).
    solo = run_order([0])
    dq_ref = _sparse_reference(
        *_dequantize_all((samples[0][0], samples[0][1], samples[0][2], samples[0][3], samples[0][4], fixed_v_scale)),
        samples[0][6],
        topk,
        samples[0][7],
        samples[0][8],
    )
    _assert_accuracy(solo, dq_ref)
    solo_bytes = _raw_bytes(solo[0]).clone()

    # Packed batch [0, 1, 2], reordered [2, 0, 1], changed neighbor [1, 0, 2] with zeroed neighbors, duplicated [0, 0].
    batched = run_order([0, 1, 2])
    assert torch.equal(_raw_bytes(batched[0]), solo_bytes), "batched sample 0 diverged from solo"

    reordered = run_order([2, 0, 1])
    assert torch.equal(_raw_bytes(reordered[1]), solo_bytes), "reordered sample 0 diverged from solo"

    changed_neighbors = run_order([1, 0, 2], override_neighbor_v=True)
    assert torch.equal(_raw_bytes(changed_neighbors[1]), solo_bytes), "changed-neighbor sample 0 diverged from solo"

    duplicated = run_order([0, 0])
    assert torch.equal(_raw_bytes(duplicated[0]), solo_bytes)
    assert torch.equal(_raw_bytes(duplicated[1]), solo_bytes)


@pytest.mark.L0
@pytest.mark.usefixtures("require_sm100_nvfp4")
def test_sm100_nvfp4_misaligned_contiguous_views_match_aligned():
    """Contiguous views starting off 16-byte boundaries normalize cleanly and match aligned inputs bit-for-bit."""
    import cudnn

    torch.manual_seed(5301)
    batch, heads, sq, sk, topk = 1, 2, 131, 259, 3
    q_aligned, k_aligned, v_aligned = _make_inputs(batch, heads, sq, sk, gain=0.5)
    index, nums, sizes = _make_metadata(batch, heads, sq, sk, topk, variable=True, sizes_mode=3)

    def _misaligned_view(tensor: torch.Tensor, elem_offset: int) -> torch.Tensor:
        pool = torch.empty(tensor.numel() + elem_offset + 16, device=tensor.device, dtype=tensor.dtype)
        view = pool[elem_offset : elem_offset + tensor.numel()].view(tensor.shape)
        view.copy_(tensor)
        assert view.is_contiguous() and view.data_ptr() % 16 != 0
        return view

    q_view = _misaligned_view(q_aligned, 1)  # +2 bytes
    k_view = _misaligned_view(k_aligned, 3)  # +6 bytes
    v_view = _misaligned_view(v_aligned, 5)  # +10 bytes

    quant_aligned = _quantize_nvfp4(q_aligned, k_aligned, v_aligned)
    quant_view = _quantize_nvfp4(q_view, k_view, v_view)
    for got, expected in zip(quant_view, quant_aligned):
        assert torch.equal(_raw_bytes(got), _raw_bytes(expected))

    out_aligned = cudnn.block_sparse_attention_nvfp4_forward(q_aligned, k_aligned, v_aligned, index, topk, sizes, nums, sparse_block_size=128)["o_tensor"]
    out_view = cudnn.block_sparse_attention_nvfp4_forward(q_view, k_view, v_view, index, topk, sizes, nums, sparse_block_size=128)["o_tensor"]
    assert torch.equal(_raw_bytes(out_view), _raw_bytes(out_aligned))

    # Direct internal kernel entry also handles misaligned quantized contiguous views.
    q4, k4, v8, q_sf, k_sf, v_scale = quant_aligned
    out_direct_view = _bsa_nvfp4_fwd(
        _misaligned_view(q4, 1),
        _misaligned_view(k4, 3),
        _misaligned_view(v8, 5),
        _misaligned_view(q_sf, 7),
        _misaligned_view(k_sf, 9),
        v_scale,
        index,
        topk,
        block_sizes=sizes,
        q2k_block_nums=nums,
    )
    assert torch.equal(_raw_bytes(out_direct_view), _raw_bytes(out_aligned))
