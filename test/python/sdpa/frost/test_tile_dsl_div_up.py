# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``tile_dsl.mask._div_up`` (KV tile and page counts of the forward kernels) and ``compute_kv_loop_bounds`` compiled
into probe kernels and compared with exact integer arithmetic for Int32 inputs up to INT32_MAX, where a naive
``a + b - 1`` or ``q_row + S_kv - S_q + tile_m`` would leave Int32; and ``apply_mask_chunk``'s keep bits on the
last KV chunk there."""

import pytest
import torch

from frost_test_utils import _dsl_installed, requires_dsl, requires_sm80

pytestmark = [pytest.mark.L0, requires_dsl, requires_sm80]

_INT32_MAX = 2**31 - 1
_CHUNK = 64
_INPUTS = [-(2**31) + 4096, -257, -256, -129, -1, 0, 1, 127, 128, 129, 255, 256, 9000] + [_INT32_MAX - k for k in range(0, 300, 7)]

if _dsl_installed():
    import cuda.bindings.driver as _cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from cudnn.frost.tile_dsl.mask import MASK_CAUSAL, MASK_PADDED, MASK_SWA, _div_up, apply_mask_chunk, compute_kv_loop_bounds

    @cute.kernel
    def _probe_kernel(in_t: cute.Tensor, out_t: cute.Tensor, n: cutlass.Int32, b: cutlass.Constexpr[int]):
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < n:
            out_t[tidx] = _div_up(cutlass.Int32(in_t[tidx]), b)

    _probe_kernel.set_name_prefix("cudnn")

    @cute.jit
    def _probe_host(in_t, out_t, n, b: cutlass.Constexpr[int], stream):
        _probe_kernel(in_t, out_t, n, b).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def _bounds_kernel(in_t: cute.Tensor, out_t: cute.Tensor, n: cutlass.Int32, cfg: cutlass.Constexpr):
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < n:
            flags, tile_n, tile_m, window_left, window_right, bottom_right = cfg
            b = compute_kv_loop_bounds(
                cutlass.Int32(in_t[tidx, 0]),
                cutlass.Int32(in_t[tidx, 1]),
                cutlass.Int32(in_t[tidx, 2]),
                window_left,
                flags,
                tile_n,
                tile_m,
                bottom_right=bottom_right,
                window_right=window_right,
            )
            out_t[tidx, 0] = b.left
            out_t[tidx, 1] = b.unmasked_lo
            out_t[tidx, 2] = b.unmasked_hi
            out_t[tidx, 3] = b.right

    _bounds_kernel.set_name_prefix("cudnn")

    @cute.kernel
    def _chunk_kernel(in_t: cute.Tensor, out_t: cute.Tensor, n: cutlass.Int32, cfg: cutlass.Constexpr):
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < n:
            flags, window_left, window_right, bottom_right = cfg
            q_abs = cutlass.Int32(in_t[tidx, 0])
            seq_kv = cutlass.Int32(in_t[tidx, 2])
            reg = cutlass.Vector.from_elements(tuple(cutlass.Float32(1.0) for _ in range(_CHUNK)), cutlass.Float32)
            masked = apply_mask_chunk(
                reg,
                q_abs,
                cutlass.Int32(in_t[tidx, 3]),
                seq_kv,
                window_left,
                flags,
                N=_CHUNK,
                bottom_right=bottom_right,
                causal_diag=seq_kv - cutlass.Int32(in_t[tidx, 1]) if bottom_right else None,
                mask_value=float("-inf"),
                window_right=window_right,
            )
            for c in range(_CHUNK):
                out_t[tidx, c] = cutlass.Int32(1) if masked[c] > cutlass.Float32(0.0) else cutlass.Int32(0)

    _chunk_kernel.set_name_prefix("cudnn")

    @cute.jit
    def _chunk_host(in_t, out_t, n, cfg: cutlass.Constexpr, stream):
        _chunk_kernel(in_t, out_t, n, cfg).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def _bounds_host(in_t, out_t, n, cfg: cutlass.Constexpr, stream):
        _bounds_kernel(in_t, out_t, n, cfg).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)


@pytest.mark.parametrize("b", [16, 32, 48, 64, 128, 256])
def test_div_up_exact_to_int32_max(b):
    assert len(_INPUTS) <= 128
    dev = torch.device("cuda")
    inp = torch.tensor(_INPUTS, dtype=torch.int32, device=dev)
    out = torch.full_like(inp, -7)
    stream = _cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (from_dlpack(inp, assumed_align=16), from_dlpack(out, assumed_align=16), cutlass.Int32(len(_INPUTS)), b, stream)
    cute.compile(_probe_host, *args)(args[0], args[1], args[2], stream)
    torch.cuda.synchronize()
    assert out.cpu().tolist() == [-(-a // b) for a in _INPUTS]


def _ceil(a, b):
    return -(-a // b)


def _kv_loop_bounds_ref(q_row, seqlen_q, seq_kv, cfg):
    flags, tile_n, tile_m, window_left, window_right, bottom_right = cfg
    diag = seq_kv - seqlen_q if bottom_right else 0
    left, right = 0, _ceil(seq_kv, tile_n)
    if flags & MASK_CAUSAL:
        right = min(right, _ceil(q_row + tile_m + window_right + diag, tile_n))
    if flags & MASK_SWA and q_row + diag > window_left:
        left = max(left, (q_row + diag - window_left) // tile_n)
    hi = right
    if flags & MASK_PADDED and seq_kv % tile_n:
        hi = min(hi, right - 1)
    if flags & MASK_CAUSAL:
        hi = min(hi, (q_row + window_right + diag) // tile_n)
    hi = max(hi, left)
    lo = left
    if flags & MASK_SWA:
        lo = max(lo, _ceil(q_row + diag + tile_m - 1 - window_left, tile_n))
    return [left, min(lo, hi), hi, right]


def _bounds_rows():
    rows = []
    for seq_kv in [1, 300, 4096, _INT32_MAX - 300, _INT32_MAX - 1, _INT32_MAX]:
        for seqlen_q in [1, 100, 129, 300]:
            for q_row in sorted({0, 128, (seqlen_q - 1) // 128 * 128}):
                if q_row < seqlen_q:
                    rows.append((q_row, seqlen_q, seq_kv))
    return rows


@pytest.mark.parametrize(
    "cfg",
    [
        ("causal|padded", 128, 128, 0, 0, True),
        ("causal|padded", 128, 256, 0, 0, True),
        ("causal", 64, 128, 0, 0, False),
        ("causal|padded", 128, 128, 0, 100, True),
        ("causal|swa|padded", 128, 128, 50, 0, True),
        ("swa|padded", 128, 256, 50, 0, True),
    ],
    ids=["causal_br", "causal_br_cga256", "causal_tl", "band_br", "causal_swa_br", "swa_br"],
)
def test_kv_loop_bounds_exact_to_int32_max(cfg):
    names = {"causal": MASK_CAUSAL, "swa": MASK_SWA, "padded": MASK_PADDED}
    cfg = (sum(names[f] for f in cfg[0].split("|")),) + cfg[1:]
    rows = _bounds_rows()
    assert len(rows) <= 128
    dev = torch.device("cuda")
    inp = torch.tensor(rows, dtype=torch.int32, device=dev)
    out = torch.full((len(rows), 4), -7, dtype=torch.int32, device=dev)
    stream = _cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (from_dlpack(inp, assumed_align=16), from_dlpack(out, assumed_align=16), cutlass.Int32(len(rows)), cfg, stream)
    cute.compile(_bounds_host, *args)(args[0], args[1], args[2], stream)
    torch.cuda.synchronize()
    got = out.cpu().tolist()
    want = [_kv_loop_bounds_ref(*r, cfg) for r in rows]
    bad = [(r, g, w) for r, g, w in zip(rows, got, want) if g != w]
    assert not bad, bad[:5]


@pytest.mark.parametrize(
    "cfg",
    [("causal|padded", 0, 100, True), ("causal", 0, 100, True), ("causal|padded", 0, 0, True), ("causal|swa|padded", 50, 100, True)],
    ids=["band_br", "band_br_unpadded", "causal_br", "band_swa_br"],
)
def test_mask_chunk_last_kv_chunk_near_int32_max(cfg):
    names = {"causal": MASK_CAUSAL, "swa": MASK_SWA, "padded": MASK_PADDED}
    flags, window_left, window_right, bottom_right = (sum(names[f] for f in cfg[0].split("|")),) + cfg[1:]
    rows = []
    for seq_kv in [_INT32_MAX - 1000, _INT32_MAX - 1, _INT32_MAX]:
        for seqlen_q in [1, 129, 300]:
            for q_row in sorted({0, seqlen_q - 1, max(seqlen_q - 101, 0)}):
                for base in [(seq_kv - 1) // _CHUNK * _CHUNK, (seq_kv - 1) // _CHUNK * _CHUNK - _CHUNK]:
                    rows.append((q_row, seqlen_q, seq_kv, base))
    assert len(rows) <= 128
    dev = torch.device("cuda")
    inp = torch.tensor(rows, dtype=torch.int32, device=dev)
    out = torch.full((len(rows), _CHUNK), -7, dtype=torch.int32, device=dev)
    stream = _cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    dcfg = (flags, window_left, window_right, bottom_right)
    args = (from_dlpack(inp, assumed_align=16), from_dlpack(out, assumed_align=16), cutlass.Int32(len(rows)), dcfg, stream)
    cute.compile(_chunk_host, *args)(args[0], args[1], args[2], stream)
    torch.cuda.synchronize()
    got = out.cpu().tolist()
    bad = []
    for (q_row, seqlen_q, seq_kv, base), g in zip(rows, got):
        anchor = q_row + (seq_kv - seqlen_q if bottom_right else 0)
        lo = anchor - window_left if flags & MASK_SWA else None
        hi = anchor + window_right + 1
        if flags & MASK_PADDED:
            hi = min(hi, seq_kv)
        want = [int((lo is None or base + c >= lo) and base + c < hi) for c in range(_CHUNK)]
        if not flags & MASK_PADDED:  # columns at or past S_kv exist only under the padding mask
            g, want = g[: seq_kv - base], want[: seq_kv - base]
        if g != want:
            bad.append(((q_row, seqlen_q, seq_kv, base), sum(g), sum(want)))
    assert not bad, bad[:5]
