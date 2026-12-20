# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check warp-role shared-memory publication in the SM90 indexer forward."""

import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("tool", ["racecheck", "synccheck"])
@pytest.mark.parametrize(
    "case",
    [
        pytest.param("test_DSA_indexer_forward_wrapper_qh16_causal_block_boundary", id="bf16"),
        pytest.param("test_DSA_indexer_forward_wrapper_fp8_sm90_thd_matches_dequant_reference", id="fp8-thd"),
        pytest.param("test_indexer_forward_sm90_fp8_k_scale_reuse[32]", id="fp8-reuse-h32"),
        pytest.param("test_indexer_forward_sm90_fp8_k_scale_reuse[64]", id="fp8-reuse-h64"),
    ],
)
def test_indexer_forward_sm90_sanitizer(case, tool):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    toolkit_sanitizer = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "compute-sanitizer"
    sanitizer = str(toolkit_sanitizer) if toolkit_sanitizer.is_file() and os.access(toolkit_sanitizer, os.X_OK) else shutil.which("compute-sanitizer")
    if sanitizer is None:
        sanitizer = next((str(p) for p in sorted(Path("/usr/local").glob("cuda*/bin/compute-sanitizer"))), None)
    if sanitizer is None:
        pytest.skip("compute-sanitizer is not installed")
    test_timeout = float(os.environ.get("CUDNN_TEST_TIMEOUT", "1500"))
    timeout = min(300.0, 0.6 * test_timeout) if test_timeout > 0 else 300.0
    child = f"import faulthandler,sys; faulthandler.dump_traceback_later({timeout * 0.9!r}); import pytest; sys.exit(pytest.main(sys.argv[1:]))"
    target = (
        Path(__file__).resolve()
        if case.startswith("test_indexer_forward_sm90_fp8_k_scale_reuse")
        else Path(__file__).with_name("test_DSA_indexer_forward.py").resolve()
    )
    cmd = [
        sanitizer,
        "--tool",
        tool,
        "--report-api-errors",
        "no",
        "--error-exitcode",
        "9",
        "--print-limit",
        "10",
        sys.executable,
        "-u",
        "-c",
        child,
        f"{target}::{case}",
        "-n0",
        "-o",
        "addopts=",
        "-p",
        "no:cacheprovider",
        "-q",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        os.killpg(proc.pid, signal.SIGKILL)
        rest, _ = proc.communicate()
        prior = exc.output.decode(errors="replace") if isinstance(exc.output, bytes) else (exc.output or "")
        raise AssertionError(f"{tool} timed out after {timeout}s\n{prior}{rest}") from None
    assert proc.returncode == 0, out[-8000:]
    assert "1 passed" in out, out[-8000:]
    summary = "ERROR SUMMARY: 0 errors" if tool == "synccheck" else "0 errors, 0 warnings"
    assert summary in out, out[-8000:]


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("heads", [32, 64])
def test_indexer_forward_sm90_fp8_k_scale_reuse(heads):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    from cudnn import DSA
    from deepseek_sparse_attention.cutedsl.dsa_reference import ref_indexer_forward
    from deepseek_sparse_attention.cutedsl.dsa_utils import quantize_fp8_1x128

    torch.manual_seed(111 + heads)
    batch, seq_q, seq_k, dim, ratio = 1, 8, 259, 128, 4
    q_ref = torch.randn(batch, seq_q, heads, dim, dtype=torch.bfloat16, device="cuda")
    k_ref = torch.randn(batch, seq_k, 1, dim, dtype=torch.bfloat16, device="cuda")
    weights = torch.randn(batch, seq_q, heads, dtype=torch.bfloat16, device="cuda") * 0.1
    q, q_scale = quantize_fp8_1x128(q_ref)
    k, k_scale = quantize_fp8_1x128(k_ref)
    offsets = torch.tensor([seq_k * ratio - seq_q], device="cuda", dtype=torch.int32)
    result = DSA.indexer_forward_wrapper(
        q,
        k,
        weights,
        ratio=ratio,
        qhead_per_kv_head=heads,
        q_causal_offsets=offsets,
        precision="fp8",
        q_scale=q_scale,
        k_scale=k_scale,
        return_lse=True,
    )
    expected = ref_indexer_forward(
        q.float() * q_scale.unsqueeze(-1),
        k.float() * k_scale.unsqueeze(-1),
        weights,
        ratio,
        q_causal_offsets=offsets,
    )
    torch.testing.assert_close(result["scores"], expected, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(result["lse"], torch.logsumexp(expected, dim=-1), atol=5e-3, rtol=5e-3)


@pytest.mark.L1
@pytest.mark.parametrize("seq_q,seq_k,offset", [(256, 128, 0), (259, 129, 258)], ids=["even", "tail"])
def test_sm90_fp8_qh64_score_and_lse(seq_q, seq_k, offset, monkeypatch, tmp_path):
    """Exercise unchecked and checked H64 stores across both full and masked tiles."""
    from cudnn import DSA
    from cudnn.deepseek_sparse_attention.indexer_forward import _interface_sm90 as sm90
    from deepseek_sparse_attention.cutedsl.dsa_utils import _require_sm90

    _require_sm90()
    cache = {}
    options = sm90.compile_options
    monkeypatch.setattr(sm90, "_compile_cache", cache)
    monkeypatch.setattr(sm90, "compile_options", lambda **kw: options(f'--keep-ptx --dump-dir="{tmp_path}"', **kw))

    # Exact dot products. The 128 features and 64 heads cancel the weight,
    # leaving a distinct score per key. Prefixes include every length from 0 to 64.
    q = torch.ones((1, seq_q, 64, 128), device="cuda").to(torch.float8_e4m3fn)
    k = torch.ones((1, seq_k, 1, 128), device="cuda").to(torch.float8_e4m3fn)
    w = torch.full(q.shape[:-1], 1 / (64 * 128), device="cuda", dtype=torch.bfloat16)
    rows = torch.arange(seq_q, device="cuda")
    cols = torch.arange(seq_k, device="cuda")
    scales = (cols.float() + 1) / 128
    result = DSA.indexer_forward_wrapper(
        q,
        k,
        w,
        ratio=4,
        qhead_per_kv_head=64,
        precision="fp8",
        q_scale=torch.ones_like(w, dtype=torch.float32),
        k_scale=scales.view(1, seq_k, 1),
        q_causal_offsets=torch.tensor([offset], dtype=torch.int32, device="cuda"),
        return_lse=True,
    )
    visible = cols[None, :] < ((rows[:, None] + offset + 1) // 4)
    expected = torch.where(visible, scales[None, :], -torch.inf).unsqueeze(0)
    torch.testing.assert_close(result["scores"], expected, atol=0, rtol=0)
    torch.testing.assert_close(result["lse"], torch.logsumexp(expected, dim=-1), atol=5e-5, rtol=5e-5)

    # Both LSE groups run apart from the producers. Only a counted, unaligned
    # barrier is valid here, even when the ID is passed through a register.
    (kernel,) = cache.values()
    ptx = kernel.__ptx__.split(".visible .entry", 1)[1]
    args = r"\s+(?:1[01]|%r\d+),\s*128\s*;"
    assert re.search(r"barrier(?:\.cta)?\.sync" + args, ptx)
    assert not re.search(r"(?:bar\.sync|barrier(?:\.cta)?\.sync\.aligned)" + args, ptx)
