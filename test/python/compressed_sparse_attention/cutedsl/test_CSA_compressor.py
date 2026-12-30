# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the fused CSA/HCA Compressor gated-pooling kernels (``cudnn.csa``).

Ported with the kernels from Megatron-LM (https://github.com/NVIDIA/Megatron-LM/pull/5984,
measurements and numerics in https://github.com/NVIDIA/Megatron-LM/issues/5968). Covers:

  - numerics of the fused region vs an fp32-intermediate eager reference, per ratio
    family: at ``ratio in {2, 4}`` ``dKV``/``dScore`` are bit-identical and the forward is
    within one bf16 rounding step on a tiny fraction of elements; at ``ratio == 128``
    the contract is faithfulness to the fp32 eager reference: all three match it
    within tolerance thresholds (differing elements <= max(1, 0.1%), max_abs <=
    1.6e-2) calibrated on this suite's input distribution — bf16's grid is relative,
    so absolute deviations scale with input magnitude — and carry fp64-oracle parity
    on inputs whose fp32 intermediates stay finite (inputs that overflow the
    reference's fp32 intermediates reproduce its NaN pattern instead: the committed
    gate's overflow-intermediate case; see docs/operations/sparse_attention/csa.md and the gate's
    scaled-input case). Both families are also compared against the verbatim
    upstream eager numerics (tolerance), over ragged THD packs including segments
    shorter than ``ratio``;
  - static-capacity padding rows (``total_comp > cu_seqlens_comp[-1]``);
  - kernel-side zero-writes to never-consumed ``dKV``/``dScore`` slots: NaN-canary
    (uninitialized) gradient buffers stay bitwise-equal to zero-initialized runs,
    every never-consumed slot class is asserted EXACTLY zero, the consumed slots
    match the eager reference per the ratio's contract, and the ``total_comp == 0``
    host fallback still hands back exact zeros;
  - run-to-run determinism of forward / ``dKV`` / ``dScore`` and the opt-in
    deterministic dAPE path (CTA-local caller workspace + fixed-order reduction,
    including strict torch deterministic mode and CUDA-graph overwrite semantics);
    the default dAPE path keeps fp32 atomics, refuses strict deterministic mode, and
    only accumulates into ``grad_ape`` — re-zeroing is the class caller's job;
  - the ratio=128 dispatch envelope: schedule selection at every nb_total bucket
    boundary, and (L1) one execution of every shipped (config, schedule) kernel —
    fast-exp, two-phase and vec=1 buckets included — against the contract;
  - CUDA graph capture: warmup -> capture fwd+bwd -> replay (including replay with new
    data and a smaller device-side true row count, checked on all four outputs and
    bitwise against a direct call), deterministic-wrapper scratch lifetime after GC,
    allocation/synchronization-free deterministic class execution, and the loud error
    when the first call for a configuration would JIT under capture;
  - ``check_support`` boundaries (validated envelope: SM90 or compute-capability
    major >= 10 for ratio {2, 4}; ratio 128 remains SM100+; coff
    {1, 2}, ratio 128 with coff {1, 2} x head_dim {128, 512}; BF16 kv/score, FP32 ape,
    int32 cu_seqlens and int32 flat-offset bounds).

The eager reference below mirrors the exact region of Megatron-LM
``Compressor._forward_thd`` (non-pre-grouped THD path) that the fused kernels replace:
gather-index build -> gather -> ``+ APE`` -> overlap-window transform (``coff == 2``
only, ``Compressor._overlap_transform_thd``; ``coff == 1`` keeps the block's own
``ratio``-token window) -> fp32 softmax -> gated weighted sum -> bf16 cast. ``mode``
selects the numerics: "upstream" reproduces the eager code exactly
(softmax weights rounded to bf16, bf16 multiply); "fp32" keeps all intermediates fp32
with a single final bf16 rounding (the fused kernels' numerics); "fp64" is an oracle.
"""

import gc

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot


def _import_compressor():
    """Import ``cudnn.csa.compressor``, skipping only on a missing cutedsl stack."""
    # Skip only when the optional cutedsl dependency stack is missing; an invalid
    # cudnn.csa package itself must fail the tests, not skip them.
    pytest.importorskip("cutlass", reason="Environment not supported: cudnn[cutedsl] not installed")
    pytest.importorskip("cuda.bindings", reason="Environment not supported: cuda-python not installed")
    from cudnn.csa import compressor

    return compressor


def _require_csa_device(ratio=4):
    """Skip unless the active GPU supports the requested compressor family."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    capability = tuple(torch.cuda.get_device_capability())
    if ratio in (2, 4):
        if capability != (9, 0) and capability[0] < 10:
            pytest.skip("ratio 2/4 requires SM90 or compute capability major >= 10")
    elif capability[0] < 10:
        pytest.skip(f"ratio {ratio} requires compute capability major >= 10")


def _bwd_smem_need_and_limit(ratio, d, coff, total_comp):
    """(per-CTA shared memory the ratio=128 backward needs, what the current device allows)."""
    from cudnn._device import device_info
    from cudnn.csa.compressor.compressor_sm100_r128 import bwd_smem_bytes_r128

    return bwd_smem_bytes_r128(ratio, d, coff, total_comp), device_info(torch.cuda.current_device()).shared_memory_per_block_optin


def _skip_if_bwd_smem_exceeds(ratio, d, coff, total_comp):
    """Skip nonempty backward plans that exceed the device's shared-memory limit."""
    if ratio != 128 or total_comp == 0:
        return
    need, limit = _bwd_smem_need_and_limit(ratio, d, coff, total_comp)
    if need > limit:
        pytest.skip(f"ratio=128 backward needs {need} B of shared memory per CTA; this device allows {limit} B")


# ---------------------------------------------------------------------------
# Eager reference (self-contained mirror of the Megatron-LM eager region)
# ---------------------------------------------------------------------------


def _batch_of_row(cu_seqlens, total):
    """Segment index owning each packed row (mirror of Megatron-LM ``batch_of_row``)."""
    n_seg = cu_seqlens.shape[0] - 1
    row_idx = torch.arange(total, device=cu_seqlens.device, dtype=torch.int64)
    return torch.bucketize(row_idx, cu_seqlens[1:], right=True).clamp(max=max(n_seg - 1, 0))


def _overlap_transform_thd(tensor, is_first_in_seg, head_dim, fill_value=0):
    """Mirror of Megatron-LM ``Compressor._overlap_transform_thd``.

    Input shape:  [total_comp, ratio, b, coff * head_dim]
    Output shape: [total_comp, 2 * ratio, b, head_dim]
    """
    n, ratio, b_dim, _ = tensor.size()
    d = head_dim
    new_tensor = tensor.new_full((n, 2 * ratio, b_dim, d), fill_value)
    new_tensor[:, ratio:] = tensor[:, :, :, d:]
    # Previous group's first-half data -- shift by 1 along dim-0.
    prev_data = torch.roll(tensor[:, :, :, :d], shifts=1, dims=0)
    # Zero-fill (or fill_value-fill) segment boundaries.
    prev_data[is_first_in_seg] = fill_value
    new_tensor[:, :ratio] = prev_data
    return new_tensor


def _eager_pool(kv, score, ape, cu_seqlens, cu_seqlens_comp, total_comp, ratio, d, coff, mode):
    """Eager pooling region (see module docstring); ``coff == 1`` skips the overlap transform."""
    device = kv.device
    row_idx = torch.arange(total_comp, device=device, dtype=cu_seqlens_comp.dtype)
    batch_ids = _batch_of_row(cu_seqlens_comp, total_comp)
    valid_comp = row_idx < cu_seqlens_comp[-1]
    local_pos = row_idx - cu_seqlens_comp[batch_ids]
    local_pos = torch.where(valid_comp, local_pos, torch.zeros_like(local_pos))
    base = cu_seqlens[batch_ids].unsqueeze(1) + local_pos.unsqueeze(1) * ratio
    base = torch.where(valid_comp.unsqueeze(1), base, torch.zeros_like(base))
    offsets = torch.arange(ratio, device=device, dtype=base.dtype).unsqueeze(0)
    gather_idx = base + offsets  # (total_comp, ratio)

    if mode == "fp32":
        kv = kv.float()
        score = score.float()
    elif mode == "fp64":
        kv = kv.double()
        score = score.double()
        ape = ape.double()

    kv_grouped = kv[gather_idx]  # (total_comp, ratio, 1, coff * d)
    score_grouped = score[gather_idx]
    score_grouped = score_grouped + ape.view(1, ratio, 1, -1)

    if coff == 2:
        is_first = local_pos == 0
        kv_grouped = _overlap_transform_thd(kv_grouped, is_first, d, fill_value=0)
        score_grouped = _overlap_transform_thd(score_grouped, is_first, d, fill_value=float("-inf"))

    if mode == "upstream":
        weights = torch.softmax(score_grouped, dim=1, dtype=torch.float32).to(kv_grouped.dtype)
        out = (kv_grouped * weights).sum(dim=1)
    elif mode == "fp32":
        weights = torch.softmax(score_grouped, dim=1, dtype=torch.float32)
        out = (kv_grouped * weights).sum(dim=1).to(torch.bfloat16)
    else:  # fp64 oracle
        weights = torch.softmax(score_grouped, dim=1, dtype=torch.float64)
        out = (kv_grouped * weights).sum(dim=1)
    return out  # (total_comp, 1, d)


# ---------------------------------------------------------------------------
# Input construction and runners
# ---------------------------------------------------------------------------


def _make_inputs(lens, d, ratio, coff, seed=1234, device="cuda"):
    """Build a seeded random THD pack (kv, score, ape, cu, cuc, total_comp, grad_out) for ``lens``."""
    total = sum(lens)
    w = coff * d
    gen = torch.Generator(device="cpu").manual_seed(seed)
    kv = torch.randn(total, 1, w, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    score = (torch.randn(total, 1, w, generator=gen, dtype=torch.float32).mul_(1.5)).to(torch.bfloat16)
    ape = torch.randn(ratio, w, generator=gen, dtype=torch.float32).mul_(0.25)
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32, device=device)
    seg_comp = torch.tensor([seg_len // ratio for seg_len in lens])
    cuc = torch.tensor([0] + list(seg_comp.cumsum(0)), dtype=torch.int32, device=device)
    total_comp = int(cuc[-1].item())
    go = torch.randn(total_comp, 1, d, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    return kv.to(device), score.to(device), ape.to(device), cu, cuc, total_comp, go.to(device)


def _run_eager(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, go, mode):
    """Forward + backward through the eager reference; returns (out, dKV, dScore, dAPE)."""
    dtype = torch.float64 if mode == "fp64" else None
    kv_l = (kv.to(dtype) if dtype else kv.clone()).requires_grad_(True)
    score_l = (score.to(dtype) if dtype else score.clone()).requires_grad_(True)
    ape_l = (ape.to(dtype) if dtype else ape.clone()).requires_grad_(True)
    out = _eager_pool(kv_l, score_l, ape_l, cu, cuc, total_comp, ratio, d, coff, mode)
    out.backward(go.to(out.dtype))
    torch.cuda.synchronize()
    return out.detach(), kv_l.grad.detach(), score_l.grad.detach(), ape_l.grad.detach()


def _run_fused(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, go):
    """Forward + backward through the fused wrappers; returns (out, dKV, dScore, dAPE)."""
    compressor = _import_compressor()
    total = kv.shape[0]
    out = compressor.csa_compressor_forward_wrapper(
        kv.view(total, -1),
        score.view(total, -1),
        ape,
        cu,
        cuc,
        ratio=ratio,
        head_dim=d,
        coff=coff,
        total_comp=total_comp,
    )["out"]
    grads = compressor.csa_compressor_backward_wrapper(
        kv.view(total, -1),
        score.view(total, -1),
        ape,
        cu,
        cuc,
        go.view(total_comp, d),
        ratio=ratio,
        head_dim=d,
        coff=coff,
    )
    torch.cuda.synchronize()
    return (
        out.view(total_comp, 1, d),
        grads["grad_kv"].view_as(kv),
        grads["grad_score"].view_as(score),
        grads["grad_ape"],
    )


def _make_batch_invariance_sample(length, d, ratio, coff, ape, seed):
    """Build one reusable sequence whose bytes survive every batch repacking."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    width = coff * d
    blocks = length // ratio
    return {
        "kv": torch.randn(length, 1, width, generator=generator, dtype=torch.float32).to(torch.bfloat16).cuda(),
        "score": (torch.randn(length, 1, width, generator=generator, dtype=torch.float32).mul_(1.5)).to(torch.bfloat16).cuda(),
        "ape": ape,
        "grad_out": torch.randn(blocks, 1, d, generator=generator, dtype=torch.float32).to(torch.bfloat16).cuda(),
        "length": length,
        "blocks": blocks,
    }


def _pack_batch_invariance_samples(samples, d, active_backward_position=None):
    """Pack reusable samples, isolating one sequence's backward gradient source."""
    lengths = [sample["length"] for sample in samples]
    blocks = [sample["blocks"] for sample in samples]
    token_prefix = [0]
    comp_prefix = [0]
    for length, count in zip(lengths, blocks):
        token_prefix.append(token_prefix[-1] + length)
        comp_prefix.append(comp_prefix[-1] + count)

    kv = torch.cat([sample["kv"] for sample in samples])
    score = torch.cat([sample["score"] for sample in samples])
    cu = torch.tensor(token_prefix, dtype=torch.int32, device="cuda")
    cuc = torch.tensor(comp_prefix, dtype=torch.int32, device="cuda")
    grad_parts = [
        sample["grad_out"] if position == active_backward_position else torch.zeros_like(sample["grad_out"]) for position, sample in enumerate(samples)
    ]
    grad_out = torch.cat(grad_parts) if comp_prefix[-1] else torch.empty(0, 1, d, dtype=torch.bfloat16, device="cuda")
    return kv, score, cu, cuc, grad_out, token_prefix, comp_prefix


def _run_batch_invariance_target(samples, target_position, d, ratio, coff, backward):
    """Run one batch layout and return only the fixed target sequence's results."""
    compressor = _import_compressor()
    active = target_position if backward else None
    kv, score, cu, cuc, grad_out, token_prefix, comp_prefix = _pack_batch_invariance_samples(samples, d, active)
    total_tokens = token_prefix[-1]
    total_comp = comp_prefix[-1]
    ape = samples[target_position]["ape"]

    if not backward:
        out = compressor.csa_compressor_forward_wrapper(
            kv.view(total_tokens, -1),
            score.view(total_tokens, -1),
            ape,
            cu,
            cuc,
            ratio=ratio,
            head_dim=d,
            coff=coff,
            total_comp=total_comp,
        )["out"]
        begin, end = comp_prefix[target_position : target_position + 2]
        return snapshot({"out": out[begin:end]})

    _skip_if_bwd_smem_exceeds(ratio, d, coff, total_comp)
    grads = compressor.csa_compressor_backward_wrapper(
        kv.view(total_tokens, -1),
        score.view(total_tokens, -1),
        ape,
        cu,
        cuc,
        grad_out.view(total_comp, d),
        ratio=ratio,
        head_dim=d,
        coff=coff,
        deterministic=True,
    )
    begin, end = token_prefix[target_position : target_position + 2]
    return snapshot(
        {
            "grad_kv": grads["grad_kv"][begin:end],
            "grad_score": grads["grad_score"][begin:end],
            "grad_ape": grads["grad_ape"],
        }
    )


@pytest.mark.L0
def test_batch_invariance_backward_checks_layout_memory(monkeypatch):
    _require_csa_device(128)
    monkeypatch.setitem(_run_batch_invariance_target.__globals__, "_bwd_smem_need_and_limit", lambda *args: (105024, 101376))
    ape = torch.zeros(128, 1024, dtype=torch.float32, device="cuda")
    target = _make_batch_invariance_sample(128, 512, 128, 2, ape, 20261120)
    with pytest.raises(pytest.skip.Exception, match="105024 B.*101376 B"):
        _run_batch_invariance_target([target], 0, 512, 128, 2, True)


_BATCH_INVARIANCE_CASES = [
    pytest.param(2, 1, 128, 257, 1024, 1, id="r2-c1-d128"),
    pytest.param(2, 2, 128, 257, 1024, 1, id="r2-c2-d128"),
    pytest.param(2, 2, 65, 257, 1024, 1, id="r2-c2-d65-scalar"),
    pytest.param(4, 1, 128, 513, 2048, 3, id="r4-c1-d128"),
    pytest.param(4, 2, 128, 513, 2048, 3, id="r4-c2-d128"),
    pytest.param(4, 1, 512, 513, 2048, 3, id="r4-c1-d512"),
    # 128 compressed neighbor rows plus the target cross the dedicated forward's
    # small/default schedule boundary without making this L0 probe resource-heavy.
    pytest.param(128, 1, 128, 129, 16384, 127, id="r128-c1-d128-small-to-default"),
    pytest.param(128, 2, 128, 129, 16384, 127, id="r128-c2-d128-small-to-default"),
    pytest.param(128, 2, 512, 129, 16384, 127, id="r128-c2-d512-small-to-default"),
]


@pytest.mark.L0
@pytest.mark.parametrize("backward", [False, True], ids=["fprop", "bprop-deterministic"])
@pytest.mark.parametrize("ratio,coff,d,target_length,large_length,short_length", _BATCH_INVARIANCE_CASES)
def test_batch_invariance(request, backward, ratio, coff, d, target_length, large_length, short_length):
    """A fixed sequence has identical bytes alone, reordered, duplicated, or beside changed neighbors."""
    _require_csa_device(ratio)
    if not backward and (ratio, coff, d) == (128, 2, 512):
        request.node.add_marker(
            pytest.mark.xfail(
                strict=False,
                reason=(
                    "known ratio-128 forward batch-size schedule boundary: the small and default "
                    "buckets use different chunk/exp arithmetic; retain the bitwise detector"
                ),
            )
        )
    ape_generator = torch.Generator(device="cpu").manual_seed(20261110)
    ape = torch.randn(ratio, coff * d, generator=ape_generator, dtype=torch.float32).mul_(0.25).cuda()
    target = _make_batch_invariance_sample(target_length, d, ratio, coff, ape, 20261111)
    large = _make_batch_invariance_sample(large_length, d, ratio, coff, ape, 20261112)
    short = _make_batch_invariance_sample(short_length, d, ratio, coff, ape, 20261113)
    expected = _run_batch_invariance_target([target], 0, d, ratio, coff, backward)

    layouts = [
        ([large, target, short], (1,)),
        ([short, target, large], (1,)),
        ([target, target], (0, 1)),
    ]
    for samples, positions in layouts:
        for position in positions:
            actual = _run_batch_invariance_target(samples, position, d, ratio, coff, backward)
            assert_bitwise(actual, expected, f"ratio={ratio} coff={coff} batch position={position}")

    changed_large = _make_batch_invariance_sample(large_length, d, ratio, coff, ape, 20261114)
    changed_short = _make_batch_invariance_sample(short_length, d, ratio, coff, ape, 20261115)
    actual = _run_batch_invariance_target([changed_large, target, changed_short], 1, d, ratio, coff, backward)
    assert_bitwise(actual, expected, f"ratio={ratio} coff={coff} changed neighbors")


_GOLDEN_CASES = [
    pytest.param(2, 1, [17, 3], id="generic-r2-c1"),
    pytest.param(4, 2, [17, 3], id="generic-r4-c2"),
    pytest.param(128, 1, [257, 129], id="dedicated-r128-c1"),
]


def _run_golden_target(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, grad_out, backward):
    """Run one golden direction, selecting the opt-in deterministic backward contract."""
    compressor = _import_compressor()
    total = kv.shape[0]
    if not backward:
        out = compressor.csa_compressor_forward_wrapper(
            kv.view(total, -1),
            score.view(total, -1),
            ape,
            cu,
            cuc,
            ratio=ratio,
            head_dim=d,
            coff=coff,
            total_comp=total_comp,
        )["out"]
        return {"out": out.view(total_comp, 1, d)}

    grads = compressor.csa_compressor_backward_wrapper(
        kv.view(total, -1),
        score.view(total, -1),
        ape,
        cu,
        cuc,
        grad_out.view(total_comp, d),
        ratio=ratio,
        head_dim=d,
        coff=coff,
        deterministic=True,
    )
    return {
        "grad_kv": grads["grad_kv"].view_as(kv),
        "grad_score": grads["grad_score"].view_as(score),
        "grad_ape": grads["grad_ape"],
    }


def _check_golden_reference(actual, kv, score, ape, cu, cuc, total_comp, ratio, d, coff, grad_out, backward):
    """Keep the numerical oracle separate from the byte-exact replay/golden checks."""
    reference = _run_eager(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, grad_out, mode="fp32")
    if backward:
        _assert_grads_vs_fp32(actual["grad_kv"], actual["grad_score"], reference[1], reference[2], ratio)
        assert (actual["grad_ape"] - reference[3]).abs().max().item() <= 1e-3
        return

    difference = (actual["out"].float() - reference[0].float()).abs()
    changed = (actual["out"] != reference[0]).sum().item()
    assert changed <= max(1, int(0.001 * actual["out"].numel())), changed
    assert difference.max().item() <= 1.6e-2


@pytest.mark.L0
@pytest.mark.parametrize("backward", [False, True], ids=["fprop", "bprop-deterministic"])
@pytest.mark.parametrize("ratio,coff,lens", _GOLDEN_CASES)
def test_determinism_golden(backward, ratio, coff, lens):
    """Replay, reference, then golden-check each generic/dedicated numerical path."""
    _require_csa_device(ratio)
    d = 128
    kv, score, ape, cu, cuc, total_comp, grad_out = _make_inputs(lens, d, ratio, coff, seed=20261110)
    _skip_if_bwd_smem_exceeds(ratio, d, coff, total_comp)
    inputs = {
        "kv": kv,
        "score": score,
        "ape": ape,
        "cu_seqlens": cu,
        "cu_seqlens_comp": cuc,
        "config": torch.tensor([ratio, d, coff, total_comp], dtype=torch.int64),
    }
    if backward:
        inputs["grad_out"] = grad_out
    original = snapshot(inputs)
    run = lambda: _run_golden_target(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, grad_out, backward)
    actual = assert_replays(run, repeats=3)
    assert_bitwise(inputs, original, "golden inputs mutated")
    _check_golden_reference(actual, kv, score, ape, cu, cuc, total_comp, ratio, d, coff, grad_out, backward)
    direction = "bprop-deterministic" if backward else "fprop"
    assert_golden(f"csa-compressor-r{ratio}-c{coff}-{direction}", inputs, actual)


def _assert_grads_vs_fp32(gkv, gs, ref_kv, ref_s, ratio):
    """dKV/dScore vs the fp32-intermediate eager reference, per the ratio's contract.

    ratio {2, 4} (generic kernels): bit-identical (the production bitwise contract,
    unchanged).
    ratio=128: deterministic tolerance contract — the fused backward reorders the
    den/S reductions (fixed chunk merge) and hoists 1/den, and some forward buckets
    use the ex2.approx fast exp, so dKV/dScore match eager within the forward-style
    tolerances instead of bitwise (thresholds calibrated on this suite's input
    distribution; they stay bitwise run-to-run, and the fp64-oracle parity assertion
    below keeps the accuracy honest on the tested finite-intermediate inputs).
    """
    if ratio in (2, 4):
        assert torch.equal(gkv, ref_kv), f"dKV must be bit-identical to the fp32 reference at ratio={ratio}"
        assert torch.equal(gs, ref_s), f"dScore must be bit-identical to the fp32 reference at ratio={ratio}"
        return
    for name, fused_t, ref_t in (("dKV", gkv, ref_kv), ("dScore", gs, ref_s)):
        diff = (fused_t.float() - ref_t.float()).abs()
        n_diff = (fused_t != ref_t).sum().item()
        assert n_diff <= max(1, int(0.001 * fused_t.numel())), (name, n_diff)
        assert diff.max().item() <= 1.6e-2, (name, diff.max().item())


_SHAPES = [
    # (lens, head_dim, ratio, coff)
    pytest.param([2048], 128, 4, 2, id="b1-d128-r4"),
    pytest.param([1023, 2048, 509], 128, 4, 2, id="ragged3-d128-r4"),
    pytest.param([2048], 512, 4, 2, id="b1-d512-r4"),
    pytest.param([3, 515, 1024, 129], 128, 4, 2, id="short-seg-d128-r4"),
    # odd head_dim exercises the scalar (vec == 1) forward layout; even head_dims all
    # take the vectorized (vec == 2) one.
    pytest.param([260], 65, 4, 2, id="b1-d65-odd-r4"),
    # a zero-length segment inside the pack (degenerate cu_seqlens entry).
    pytest.param([64, 0, 253, 3], 128, 4, 2, id="empty-seg-d128-r4"),
    # static slot capacity: trailing zero-length segments after a zero-block one.
    pytest.param([64, 253, 3, *[0] * 61], 128, 4, 2, id="trailing-empty-d128-r4"),
    # coff == 1: the non-overlapping window form (win = ratio, own-block tokens only).
    pytest.param([2048], 128, 4, 1, id="b1-d128-r4-coff1"),
    pytest.param([1023, 2048, 509], 128, 4, 1, id="ragged3-d128-r4-coff1"),
    pytest.param([2048], 512, 4, 1, id="b1-d512-r4-coff1"),
    pytest.param([3, 515, 1024, 129], 128, 4, 1, id="short-seg-d128-r4-coff1"),
    pytest.param([260], 65, 4, 1, id="b1-d65-odd-r4-coff1"),
    pytest.param([64, 0, 253, 3], 128, 4, 1, id="empty-seg-d128-r4-coff1"),
    # ratio=2 (generic kernels; the compression ratio used in production training):
    # the same shape classes as the ratio=4 rows above, both window forms. The
    # short-seg pack leads with a 1-token segment so the seqlen < ratio class is
    # still exercised at ratio=2.
    pytest.param([2048], 128, 2, 2, id="b1-d128-r2"),
    pytest.param([1023, 2048, 509], 128, 2, 2, id="ragged3-d128-r2"),
    pytest.param([2048], 512, 2, 2, id="b1-d512-r2"),
    pytest.param([1, 515, 1024, 129], 128, 2, 2, id="short-seg-d128-r2"),
    pytest.param([260], 65, 2, 2, id="b1-d65-odd-r2"),
    pytest.param([64, 0, 253, 3], 128, 2, 2, id="empty-seg-d128-r2"),
    pytest.param([2048], 128, 2, 1, id="b1-d128-r2-coff1"),
    pytest.param([1023, 2048, 509], 128, 2, 1, id="ragged3-d128-r2-coff1"),
    pytest.param([2048], 512, 2, 1, id="b1-d512-r2-coff1"),
    pytest.param([1, 515, 1024, 129], 128, 2, 1, id="short-seg-d128-r2-coff1"),
    pytest.param([260], 65, 2, 1, id="b1-d65-odd-r2-coff1"),
    pytest.param([64, 0, 253, 3], 128, 2, 1, id="empty-seg-d128-r2-coff1"),
    # ratio=128 (dedicated r128 kernels; coff {1, 2} x head_dim {128, 512}). The edge
    # pack covers zero-block segments (127, 3), a literal empty segment, an
    # exactly-one-block segment (128), a 1-token tail (129) and other tails.
    pytest.param([8192], 128, 128, 1, id="b1x8192-d128-r128c1"),
    pytest.param([1023, 2048, 509], 128, 128, 1, id="ragged3-d128-r128c1"),
    pytest.param([127, 8192, 0, 129, 128, 3, 515, 1024], 128, 128, 1, id="edgepack-d128-r128c1"),
    pytest.param([2048, 509, 3, *[0] * 61], 128, 128, 1, id="trailing-empty-d128-r128c1"),
    pytest.param([8192], 128, 128, 2, id="b1x8192-d128-r128c2"),
    pytest.param([127, 8192, 0, 129, 128, 3, 515, 1024], 128, 128, 2, id="edgepack-d128-r128c2"),
    pytest.param([2048, 509], 512, 128, 1, id="ragged2-d512-r128c1"),
    pytest.param([8192], 512, 128, 2, id="b1x8192-d512-r128c2"),
]


# ---------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("lens,d,ratio,coff", _SHAPES)
def test_numerics_vs_references(lens, d, ratio, coff):
    """Fused fwd+bwd vs fp32-eager (bitwise dKV/dScore at ratio {2, 4}, tolerance at
    ratio=128), upstream eager, and fp64 oracle."""
    _require_csa_device(ratio)
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs(lens, d, ratio, coff)
    _skip_if_bwd_smem_exceeds(ratio, d, coff, total_comp)

    r_fused = _run_fused(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, go)
    r_fp32 = _run_eager(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, go, mode="fp32")
    r_up = _run_eager(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, go, mode="upstream")
    r_fp64 = _run_eager(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, go, mode="fp64")

    # vs fp32-intermediate eager reference (the fused kernels' numerics contract):
    # dKV / dScore bit-identical at ratio {2, 4} / within the forward-style tolerances at
    # ratio=128 (see _assert_grads_vs_fp32); forward within one bf16 rounding step on
    # a tiny fraction of elements; dAPE within fp32 atomics reorder noise.
    _assert_grads_vs_fp32(r_fused[1], r_fused[2], r_fp32[1], r_fp32[2], ratio)
    fwd_diff = (r_fused[0].float() - r_fp32[0].float()).abs()
    n_diff = (r_fused[0] != r_fp32[0]).sum().item()
    assert n_diff <= max(1, int(0.001 * r_fused[0].numel())), n_diff
    assert fwd_diff.max().item() <= 1.6e-2
    assert (r_fused[3] - r_fp32[3]).abs().max().item() <= 1e-3

    # vs the verbatim upstream eager numerics: not bit-identical (the eager path rounds
    # softmax weights to bf16 and multiplies in bf16), but close.
    for fused_t, up_t in zip(r_fused, r_up):
        assert torch.allclose(fused_t.float(), up_t.float(), rtol=0, atol=0.1)

    # vs the fp64 oracle. ratio=128: the contract's fp64-parity gate — per tensor the
    # fused output must be at least as close to the oracle as the FP32-INTERMEDIATE
    # eager reference, the comparator the contract names (comparing against the
    # bf16-weight upstream path instead would be materially looser). ratio {2, 4} keeps
    # its historical check against the upstream numerics it replaced (its contract pins
    # dKV/dScore bitwise-to-fp32-eager above and has no fp64-parity clause).
    eager_ref = r_fp32 if ratio == 128 else r_up
    for i in range(4):
        err_fused = (r_fused[i].double() - r_fp64[i].double()).abs().max().item()
        err_eager = (eager_ref[i].double() - r_fp64[i].double()).abs().max().item()
        assert err_fused <= err_eager * (1 + 1e-6) + 1e-4, (i, err_fused, err_eager)


@pytest.mark.L0
@pytest.mark.parametrize("ratio", [2, 4])
@pytest.mark.parametrize("coff", [1, 2])
def test_replay_determinism(ratio, coff):
    """Forward, dKV and dScore replay bitwise identically run to run (dAPE is exempt)."""
    _require_csa_device(ratio)
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs([1023, 2048, 509], 128, ratio, coff)
    runs = [_run_fused(kv, score, ape, cu, cuc, total_comp, ratio, 128, coff, go) for _ in range(3)]
    for other in runs[1:]:
        assert torch.equal(runs[0][0], other[0])
        assert torch.equal(runs[0][1], other[1])
        assert torch.equal(runs[0][2], other[2])
        # dAPE is accumulated with fp32 atomics; equality is not guaranteed, closeness is.
        assert torch.allclose(runs[0][3], other[3], rtol=0, atol=1e-3)


@pytest.mark.L0
def test_replay_determinism_r128():
    """ratio=128 mirror of test_replay_determinism (fixed chunk boundaries, no dKV/dScore atomics)."""
    _require_csa_device(128)
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs([1023, 2048, 509], 128, 128, 1)
    runs = [_run_fused(kv, score, ape, cu, cuc, total_comp, 128, 128, 1, go) for _ in range(3)]
    for other in runs[1:]:
        assert torch.equal(runs[0][0], other[0])
        assert torch.equal(runs[0][1], other[1])
        assert torch.equal(runs[0][2], other[2])
        assert torch.allclose(runs[0][3], other[3], rtol=0, atol=1e-3)


def _fused_forward(kv, score, ape, cu, cuc, total_comp, ratio, d, coff):
    """Forward only through the fused wrapper; returns out as (total_comp, 1, d)."""
    compressor = _import_compressor()
    total = kv.shape[0]
    out = compressor.csa_compressor_forward_wrapper(
        kv.view(total, -1), score.view(total, -1), ape, cu, cuc, ratio=ratio, head_dim=d, coff=coff, total_comp=total_comp
    )["out"]
    torch.cuda.synchronize()
    return out.view(total_comp, 1, d)


# Every ratio=128 forward schedule: (coff, d, nb) per bucket (small <= 128 rows, default, large >= 1024 rows).
# c1d512-small and c2d128-large run their default bucket's schedule; the d=512 large packs are L1.
_R128_FWD_BUCKETS = [
    pytest.param(1, 128, 64, id="c1d128-small", marks=pytest.mark.L0),
    pytest.param(1, 128, 300, id="c1d128-default", marks=pytest.mark.L0),
    pytest.param(1, 128, 1024, id="c1d128-large-twophase", marks=pytest.mark.L0),
    pytest.param(2, 128, 64, id="c2d128-small", marks=pytest.mark.L0),
    pytest.param(2, 128, 300, id="c2d128-default", marks=pytest.mark.L0),
    pytest.param(1, 512, 300, id="c1d512-default", marks=pytest.mark.L0),
    pytest.param(1, 512, 1024, id="c1d512-large", marks=pytest.mark.L1),
    pytest.param(2, 512, 64, id="c2d512-small", marks=pytest.mark.L0),
    pytest.param(2, 512, 300, id="c2d512-default", marks=pytest.mark.L0),
    pytest.param(2, 512, 1024, id="c2d512-large", marks=pytest.mark.L1),
]


@pytest.mark.parametrize(
    "case",
    [
        "nan_score",  # one NaN score, not in its window's first chunk
        "posinf_score",  # one +inf score, not in its window's first chunk
        "neginf_ape_chunk_start",  # -inf APE row 64: a masked position that starts a chunk
        "neginf_ape_whole_chunk",  # -inf APE rows 64..127: chunks with no finite position
        "neginf_ape_all",  # every position masked: the eager softmax is NaN everywhere
    ],
)
@pytest.mark.parametrize("coff,d,nb", _R128_FWD_BUCKETS)
def test_r128_forward_special_values_match_eager(coff, d, nb, case):
    """ratio=128 forward with special values at single window positions, in every schedule bucket.

    The forward merges per-chunk softmax partials. The output's NaN pattern must equal the fp32 eager
    reference's, and the finite elements must stay within the r128 tolerance contract: a NaN or +inf
    position makes its output NaN, and a -inf position gets weight 0 wherever it falls in a chunk.
    """
    _require_csa_device(128)
    ratio = 128
    kv, score, ape, cu, cuc, total_comp, _ = _make_inputs([nb * ratio], d, ratio, coff)
    if case.endswith("_score"):
        # Block 1, own-half position 100, column 0 of the own-half projection.
        score[ratio + 100, 0, d if coff == 2 else 0] = float("nan") if case == "nan_score" else float("inf")
    else:
        rows = {"neginf_ape_chunk_start": slice(64, 65), "neginf_ape_whole_chunk": slice(64, 128), "neginf_ape_all": slice(0, ratio)}[case]
        ape[rows] = float("-inf")

    out = _fused_forward(kv, score, ape, cu, cuc, total_comp, ratio, d, coff).float()
    ref = _eager_pool(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, mode="fp32").float()
    assert torch.equal(out.isnan(), ref.isnan()), (int(out.isnan().sum()), int(ref.isnan().sum()))
    if case.endswith("_score"):
        assert ref[1, 0, 0].isnan()
    finite = ~ref.isnan()
    if finite.any():
        diff = (out[finite] - ref[finite]).abs()
        assert diff.max().item() <= 1.6e-2, diff.max().item()
        assert (diff > 0).sum().item() <= max(1, int(0.001 * diff.numel()))


# ---------------------------------------------------------------------------
# ratio=128 dispatch envelope: every shipped schedule bucket
# ---------------------------------------------------------------------------


def _r128_module():
    _import_compressor()
    from cudnn.csa.compressor import compressor_sm100_r128

    return compressor_sm100_r128


# Expected shipped schedules per (coff, d, nb_total) bucket — hardcoded on purpose: an
# edit that silently changes any shipped launch geometry or bucket boundary must fail
# here. Forward tuples are (vec, tchunks, threads_x, twophase, fastexp); backward
# tuples are (vec, tchunks, threads_x, fastexp, goreuse).
_FWD_BUCKETS = [
    (1, 128, 64, (2, 8, 32, False, False)),  # small
    (1, 128, 256, (2, 4, 32, False, False)),  # default
    (1, 128, 1024, (4, 4, 32, True, True)),  # large: two-phase + fast exp
    (2, 128, 64, (2, 16, 32, False, True)),  # small (fast exp)
    (2, 128, 256, (2, 8, 32, False, True)),  # default (fast exp; no large entry)
    (1, 512, 256, (2, 4, 32, False, False)),  # default (no small entry)
    (1, 512, 1024, (4, 4, 32, False, True)),  # large
    (2, 512, 64, (2, 8, 32, False, True)),  # small
    (2, 512, 256, (4, 4, 32, False, False)),  # default
    (2, 512, 1024, (4, 4, 32, False, True)),  # large
]
_BWD_BUCKETS = [
    (1, 128, 64, (1, 8, 32, False, True)),  # small pack: vec=1, exact exp, grad_out reuse
    (1, 128, 256, (2, 8, 32, True, False)),  # default (fast exp; goreuse measured slower here)
    (2, 128, 64, (1, 8, 32, False, True)),  # small
    (2, 128, 256, (2, 8, 32, True, True)),  # default
    (1, 512, 256, (2, 4, 32, True, True)),  # default (tchunks=4 at coff=1, d>=512)
    (2, 512, 64, (2, 8, 32, True, True)),  # no bwd small entry at d=512 -> default
    (2, 512, 256, (2, 8, 32, True, True)),  # default
]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_r128_dispatch_boundaries():
    """Schedule selection flips exactly at the documented nb_total bucket boundaries."""
    M = _r128_module()
    for coff, d in ((1, 128), (2, 128), (1, 512), (2, 512)):
        small = M._fwd_schedule_r128(128, d, coff, M._SMALL_NB_MAX)
        first_default = M._fwd_schedule_r128(128, d, coff, M._SMALL_NB_MAX + 1)
        last_default = M._fwd_schedule_r128(128, d, coff, M._LARGE_NB_MIN - 1)
        large = M._fwd_schedule_r128(128, d, coff, M._LARGE_NB_MIN)
        assert first_default == last_default, (coff, d)  # one default bucket in between
        if (coff, d) in M._SMALL_SCHEDULES:
            assert small != first_default, (coff, d)
        else:
            assert small == first_default, (coff, d)
        if (coff, d) in M._LARGE_SCHEDULES:
            assert large != last_default, (coff, d)
        else:
            assert large == last_default, (coff, d)
        bwd_small = M._bwd_schedule_r128(128, d, coff, M._BWD_SMALL_NB_MAX)
        bwd_default = M._bwd_schedule_r128(128, d, coff, M._BWD_SMALL_NB_MAX + 1)
        if (coff, d) in M._BWD_SMALL_SCHEDULES:
            assert bwd_small != bwd_default, (coff, d)
        else:
            assert bwd_small == bwd_default, (coff, d)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_r128_dispatch_expected_schedules():
    """Every shipped (config, nb_total bucket) selects exactly the audited schedule."""
    M = _r128_module()
    for coff, d, nb, expected in _FWD_BUCKETS:
        assert M._fwd_schedule_r128(128, d, coff, nb) == expected, ("fwd", coff, d, nb)
    for coff, d, nb, expected in _BWD_BUCKETS:
        assert M._bwd_schedule_r128(128, d, coff, nb) == expected, ("bwd", coff, d, nb)


_ENVELOPE_CASES = [
    # (coff, d, nb_rows): one case per unique shipped (config, schedule) kernel, fwd
    # and bwd together — the 10 forward + 6 backward shipped kernels across 10 cases
    # (single-segment packs of nb_rows * ratio tokens land in the intended buckets).
    pytest.param(1, 128, 64, id="c1d128-small"),
    pytest.param(1, 128, 256, id="c1d128-default"),
    pytest.param(1, 128, 1024, id="c1d128-large"),
    pytest.param(2, 128, 64, id="c2d128-small"),
    pytest.param(2, 128, 256, id="c2d128-default"),
    pytest.param(1, 512, 256, id="c1d512-default"),
    pytest.param(1, 512, 1024, id="c1d512-large"),
    pytest.param(2, 512, 64, id="c2d512-small"),
    pytest.param(2, 512, 256, id="c2d512-default"),
    pytest.param(2, 512, 1024, id="c2d512-large"),
]


@pytest.mark.L1
@pytest.mark.parametrize("coff,d,nb_rows", _ENVELOPE_CASES)
def test_r128_envelope_execution(coff, d, nb_rows):
    """Execute every shipped schedule bucket once against the full contract: tolerance
    vs the fp32 eager reference, fp64-oracle parity, and 2-run bitwise determinism —
    covering the fast-exp, two-phase and vec=1 variants the (smaller) L0 shapes never
    reach."""
    _require_csa_device(128)
    M = _r128_module()
    ratio = 128
    # The shape must land in the intended bucket for BOTH directions (the wrappers
    # select schedules through these exact functions).
    exp_fwd = {(c, dd, n): e for c, dd, n, e in _FWD_BUCKETS}[(coff, d, nb_rows)]
    assert M._fwd_schedule_r128(ratio, d, coff, nb_rows) == exp_fwd
    exp_bwd = {(c, dd, n): e for c, dd, n, e in _BWD_BUCKETS}.get((coff, d, nb_rows))
    if exp_bwd is not None:
        assert M._bwd_schedule_r128(ratio, d, coff, nb_rows) == exp_bwd

    kv, score, ape, cu, cuc, total_comp, go = _make_inputs([nb_rows * ratio], d, ratio, coff)
    assert total_comp == nb_rows
    _skip_if_bwd_smem_exceeds(ratio, d, coff, total_comp)
    r1 = _run_fused(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, go)
    r2 = _run_fused(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, go)
    # Bitwise run-to-run determinism holds in EVERY bucket (incl. fast exp/two-phase).
    for i in range(3):
        assert torch.equal(r1[i], r2[i]), i
    assert torch.allclose(r1[3], r2[3], rtol=0, atol=1e-3)

    r_fp32 = _run_eager(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, go, mode="fp32")
    _assert_grads_vs_fp32(r1[1], r1[2], r_fp32[1], r_fp32[2], ratio)
    assert (r1[0] != r_fp32[0]).sum().item() <= max(1, int(0.001 * r1[0].numel()))
    assert (r1[0].float() - r_fp32[0].float()).abs().max().item() <= 1.6e-2
    assert (r1[3] - r_fp32[3]).abs().max().item() <= 1e-3

    # fp64-oracle parity in EVERY shipped bucket (the contract's accuracy clause on
    # finite-intermediate inputs), so the large-bucket schedules are held to the full
    # contract here too.
    r_fp64 = _run_eager(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, go, mode="fp64")
    for i in range(4):
        err_fused = (r1[i].double() - r_fp64[i].double()).abs().max().item()
        err_eager = (r_fp32[i].double() - r_fp64[i].double()).abs().max().item()
        assert err_fused <= err_eager * (1 + 1e-6) + 1e-4, (i, err_fused, err_eager)


_PADDING_SHAPES = [
    # (lens, head_dim, ratio, coff, pad); the first case has a LEADING segment shorter
    # than ratio (0 compressed blocks), proving capacity rows do not read across its
    # boundary and are exact zeros.
    ([3, 515, 1024, 129], 128, 4, 2, 8),
    ([1023, 2048, 509], 128, 4, 2, 8),
    ([3, 515, 1024, 129], 128, 4, 1, 8),
    ([1023, 2048, 509], 128, 4, 1, 8),
    # ratio=2: same classes. The [1, 1] pack isolates the padding-only path
    # (nb_valid == 0 with a positive static capacity).
    ([1, 515, 1024, 129], 128, 2, 2, 8),
    ([1023, 2048, 509], 128, 2, 2, 8),
    ([1, 1], 128, 2, 2, 8),
    ([1, 515, 1024, 129], 128, 2, 1, 8),
    ([1023, 2048, 509], 128, 2, 1, 8),
    ([1, 1], 128, 2, 1, 8),
]


@pytest.mark.L0
@pytest.mark.parametrize("lens,d,ratio,coff,pad", _PADDING_SHAPES)
def test_static_capacity_padding(lens, d, ratio, coff, pad):
    """Static-capacity rows are exact-zero forward outputs with ignored gradients."""
    _require_csa_device(ratio)
    kv, score, ape, cu, cuc, total_true, _ = _make_inputs(lens, d, ratio, coff)
    capacity = total_true + pad
    gen = torch.Generator(device="cpu").manual_seed(7)
    go = torch.randn(capacity, 1, d, generator=gen, dtype=torch.float32)
    go = go.to(torch.bfloat16).cuda()
    go_zero_pad = go.clone()
    go_zero_pad[total_true:] = 0

    r_fused = _run_fused(kv, score, ape, cu, cuc, capacity, ratio, d, coff, go)
    r_fp32 = _run_eager(kv, score, ape, cu, cuc, capacity, ratio, d, coff, go_zero_pad, mode="fp32")

    # Valid rows preserve the existing numerical contract. Every capacity-only row is
    # exactly zero, including the all-short nb_valid == 0 case.
    if total_true:
        assert (r_fused[0][:total_true] != r_fp32[0][:total_true]).sum().item() <= max(1, int(0.001 * r_fused[0][:total_true].numel()))
        assert (r_fused[0][:total_true].float() - r_fp32[0][:total_true].float()).abs().max().item() <= 1.6e-2
    assert torch.count_nonzero(r_fused[0][total_true:]).item() == 0

    # Backward: incoming gradients on padding rows are ignored by design -- the fused
    # gradients (computed with NONZERO padding-row grads) match the eager reference run
    # with zeroed padding-row grads bit-for-bit on dKV/dScore.
    assert torch.equal(r_fused[1], r_fp32[1])
    assert torch.equal(r_fused[2], r_fp32[2])
    assert (r_fused[3] - r_fp32[3]).abs().max().item() <= 1e-3

    # And explicitly: nonzero vs zero padding-row grads produce identical fused grads.
    r_fused_zero = _run_fused(kv, score, ape, cu, cuc, capacity, ratio, d, coff, go_zero_pad)
    assert torch.equal(r_fused[1], r_fused_zero[1])
    assert torch.equal(r_fused[2], r_fused_zero[2])


@pytest.mark.L0
@pytest.mark.parametrize("coff", [1, 2])
@pytest.mark.parametrize("deterministic", [False, True])
def test_empty_output(coff, deterministic):
    """total_comp == 0 launches nothing and returns well-formed empty/zero tensors."""
    _require_csa_device()
    compressor = _import_compressor()
    d, ratio = 128, 4
    w = coff * d
    kv = torch.randn(2, w, device="cuda").to(torch.bfloat16)
    score = torch.randn(2, w, device="cuda").to(torch.bfloat16)
    ape = torch.randn(ratio, w, device="cuda")
    cu = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    cuc = torch.tensor([0, 0], dtype=torch.int32, device="cuda")
    out = compressor.csa_compressor_forward_wrapper(kv, score, ape, cu, cuc, ratio=ratio, head_dim=d, coff=coff, total_comp=0)["out"]
    assert out.shape == (0, d) and out.dtype == torch.bfloat16
    grads = compressor.csa_compressor_backward_wrapper(kv, score, ape, cu, cuc, out, ratio=ratio, head_dim=d, coff=coff, deterministic=deterministic)
    assert grads["grad_kv"].abs().sum().item() == 0
    assert grads["grad_score"].abs().sum().item() == 0
    assert grads["grad_ape"].abs().sum().item() == 0


@pytest.mark.L0
@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "deterministic"])
@pytest.mark.parametrize("ratio,capacity", [(4, 5), (128, 3)], ids=["generic-r4", "dedicated-r128"])
def test_all_short_static_capacity_is_zero(deterministic, ratio, capacity):
    """A positive graph capacity is safe when the whole THD pack is shorter than ratio."""
    _require_csa_device(ratio)
    compressor = _import_compressor()
    d, coff = 128, 1
    total_tokens = ratio - 1
    kv = torch.full((total_tokens, d), float("nan"), dtype=torch.bfloat16, device="cuda")
    score = torch.full_like(kv, float("nan"))
    ape = torch.full((ratio, d), float("nan"), dtype=torch.float32, device="cuda")
    cu = torch.tensor([0, total_tokens], dtype=torch.int32, device="cuda")
    cuc = torch.tensor([0, 0], dtype=torch.int32, device="cuda")
    grad_out = torch.randn(capacity, d, device="cuda").to(torch.bfloat16)

    out = compressor.csa_compressor_forward_wrapper(
        kv,
        score,
        ape,
        cu,
        cuc,
        ratio=ratio,
        head_dim=d,
        coff=coff,
        total_comp=capacity,
    )["out"]
    grads = compressor.csa_compressor_backward_wrapper(
        kv,
        score,
        ape,
        cu,
        cuc,
        grad_out,
        ratio=ratio,
        head_dim=d,
        coff=coff,
        deterministic=deterministic,
    )

    assert torch.count_nonzero(out).item() == 0
    assert torch.count_nonzero(grads["grad_kv"]).item() == 0
    assert torch.count_nonzero(grads["grad_score"]).item() == 0
    assert torch.count_nonzero(grads["grad_ape"]).item() == 0


@pytest.mark.L0
@pytest.mark.parametrize("coff", [1, 2])
def test_backward_wrapper_zeros_when_no_blocks(coff):
    """Multi-segment packs where NO segment reaches ratio tokens: total_comp == 0, so
    the kernel cannot launch and the wrapper must hand back exact-zero grads (the
    host-side zeros fallback behind the uninitialized-buffer optimization)."""
    _require_csa_device()
    compressor = _import_compressor()
    d, ratio = 128, 4
    w = coff * d
    lens = [3, 2, 1]
    total = sum(lens)
    kv = torch.randn(total, w, device="cuda").to(torch.bfloat16)
    score = torch.randn(total, w, device="cuda").to(torch.bfloat16)
    ape = torch.randn(ratio, w, device="cuda")
    cu = torch.tensor([0, 3, 5, 6], dtype=torch.int32, device="cuda")
    cuc = torch.tensor([0, 0, 0, 0], dtype=torch.int32, device="cuda")
    go = torch.empty(0, d, dtype=torch.bfloat16, device="cuda")
    grads = compressor.csa_compressor_backward_wrapper(kv, score, ape, cu, cuc, go, ratio=ratio, head_dim=d, coff=coff)
    assert grads["grad_kv"].shape == kv.shape and grads["grad_kv"].abs().sum().item() == 0
    assert grads["grad_score"].shape == score.shape and grads["grad_score"].abs().sum().item() == 0
    assert grads["grad_ape"].abs().sum().item() == 0


def _never_consumed_mask(lens, total_tokens, d, ratio, coff):
    """Boolean ``(total_tokens, coff * d)`` mask of dKV/dScore slots no output row reads.

    Mirrors the kernel's zero-write ownership classes exactly: per-segment tail tokens
    (``seqlen % ratio``, all columns), whole segments shorter than ``ratio``, for
    ``coff == 2`` the first-half columns of each segment's LAST block's own tokens (no
    next in-segment block consumes them), and token-capacity padding beyond
    ``cu_seqlens[-1]``.
    """
    w = coff * d
    mask = torch.zeros(total_tokens, w, dtype=torch.bool)
    pos = 0
    for seg_len in lens:
        nb = seg_len // ratio
        if nb == 0:
            mask[pos : pos + seg_len] = True
        else:
            mask[pos + nb * ratio : pos + seg_len] = True
            if coff == 2:
                mask[pos + (nb - 1) * ratio : pos + nb * ratio, :d] = True
        pos += seg_len
    mask[pos:] = True
    return mask


_CANARY_SHAPES = [
    # (lens, head_dim, ratio, coff, pad, tok_pad) — every never-consumed dKV/dScore
    # slot class must be hit: segment tails (seqlen % ratio), the last block's
    # first-half columns (coff == 2 only), whole segments shorter than ratio (zero
    # blocks), static-capacity padding rows (pad > 0 extra grad_out rows), and static
    # token-capacity padding of the gradient buffers themselves (tok_pad > 0 tokens
    # beyond cu_seqlens[-1]).
    pytest.param([2048], 128, 4, 2, 0, 0, id="b1-d128"),
    pytest.param([1023, 2048, 509], 128, 4, 2, 0, 0, id="ragged3-d128"),
    pytest.param([3, 515, 1024, 129], 128, 4, 2, 0, 0, id="short-seg-d128"),
    pytest.param([5, 6, 7], 128, 4, 2, 0, 0, id="all-tiny-d128"),
    pytest.param([1023, 2048, 509], 512, 4, 2, 0, 0, id="ragged3-d512"),
    pytest.param([3, 515, 1024, 129], 128, 4, 2, 8, 0, id="short-seg-d128-padded"),
    pytest.param([1023, 2048, 509], 128, 4, 2, 8, 0, id="ragged3-d128-padded"),
    pytest.param([1023, 2048, 509], 128, 4, 2, 0, 37, id="ragged3-d128-tokpad"),
    pytest.param([3, 515, 1024, 129], 128, 4, 2, 8, 21, id="short-seg-d128-padded-tokpad"),
    # ratio=4, coff == 1 (own-block window): same shapes as the coff=2 rows above; the
    # zero classes drop the first-half-column class (no overlap halves at coff=1).
    pytest.param([2048], 128, 4, 1, 0, 0, id="b1-d128-coff1"),
    pytest.param([1023, 2048, 509], 128, 4, 1, 0, 0, id="ragged3-d128-coff1"),
    pytest.param([3, 515, 1024, 129], 128, 4, 1, 0, 0, id="short-seg-d128-coff1"),
    pytest.param([5, 6, 7], 128, 4, 1, 0, 0, id="all-tiny-d128-coff1"),
    pytest.param([1023, 2048, 509], 512, 4, 1, 0, 0, id="ragged3-d512-coff1"),
    pytest.param([3, 515, 1024, 129], 128, 4, 1, 8, 0, id="short-seg-d128-padded-coff1"),
    pytest.param([1023, 2048, 509], 128, 4, 1, 8, 0, id="ragged3-d128-padded-coff1"),
    pytest.param([1023, 2048, 509], 128, 4, 1, 0, 37, id="ragged3-d128-tokpad-coff1"),
    pytest.param([3, 515, 1024, 129], 128, 4, 1, 8, 21, id="short-seg-d128-padded-tokpad-coff1"),
    # ratio=2 (generic kernels): the same never-consumed slot classes as the ratio=4
    # rows above; the tiny-segment packs shrink to lengths 0-1 so the zero-block
    # (seqlen < ratio) class is still hit at ratio=2.
    pytest.param([2048], 128, 2, 2, 0, 0, id="b1-d128-r2"),
    pytest.param([1023, 2048, 509], 128, 2, 2, 0, 0, id="ragged3-d128-r2"),
    pytest.param([1, 515, 1024, 129], 128, 2, 2, 0, 0, id="short-seg-d128-r2"),
    pytest.param([1, 2, 3], 128, 2, 2, 0, 0, id="all-tiny-d128-r2"),
    pytest.param([1023, 2048, 509], 512, 2, 2, 0, 0, id="ragged3-d512-r2"),
    pytest.param([1, 515, 1024, 129], 128, 2, 2, 8, 0, id="short-seg-d128-r2-padded"),
    pytest.param([1023, 2048, 509], 128, 2, 2, 8, 0, id="ragged3-d128-r2-padded"),
    pytest.param([1023, 2048, 509], 128, 2, 2, 0, 37, id="ragged3-d128-r2-tokpad"),
    pytest.param([1, 515, 1024, 129], 128, 2, 2, 8, 21, id="short-seg-d128-r2-padded-tokpad"),
    pytest.param([2048], 128, 2, 1, 0, 0, id="b1-d128-r2-coff1"),
    pytest.param([1023, 2048, 509], 128, 2, 1, 0, 0, id="ragged3-d128-r2-coff1"),
    pytest.param([1, 515, 1024, 129], 128, 2, 1, 0, 0, id="short-seg-d128-r2-coff1"),
    pytest.param([1, 2, 3], 128, 2, 1, 0, 0, id="all-tiny-d128-r2-coff1"),
    pytest.param([1023, 2048, 509], 512, 2, 1, 0, 0, id="ragged3-d512-r2-coff1"),
    pytest.param([1, 515, 1024, 129], 128, 2, 1, 8, 0, id="short-seg-d128-r2-padded-coff1"),
    pytest.param([1023, 2048, 509], 128, 2, 1, 8, 0, id="ragged3-d128-r2-padded-coff1"),
    pytest.param([1023, 2048, 509], 128, 2, 1, 0, 37, id="ragged3-d128-r2-tokpad-coff1"),
    pytest.param([1, 515, 1024, 129], 128, 2, 1, 8, 21, id="short-seg-d128-r2-padded-tokpad-coff1"),
    # ratio=128: the zero classes are up to 127 tokens each (tails, zero-block
    # segments) plus the coff=2 last-block first-half (128 rows).
    pytest.param([1023, 2048, 509], 128, 128, 1, 0, 0, id="ragged3-d128-r128c1"),
    pytest.param([127, 8192, 0, 129, 128, 3, 515, 1024], 128, 128, 1, 8, 21, id="edgepack-d128-r128c1-padded-tokpad"),
    pytest.param([127, 8192, 0, 129, 128, 3, 515, 1024], 128, 128, 2, 8, 21, id="edgepack-d128-r128c2-padded-tokpad"),
    pytest.param([2048, 509], 512, 128, 2, 8, 21, id="ragged2-d512-r128c2-padded-tokpad"),
]


@pytest.mark.L0
@pytest.mark.parametrize("lens,d,ratio,coff,pad,tok_pad", _CANARY_SHAPES)
def test_backward_fills_uninitialized_buffers(lens, d, ratio, coff, pad, tok_pad):
    """NaN-canary: the backward kernel fully overwrites garbage dKV/dScore buffers.

    The kernel writes exact zeros to every never-consumed slot itself (there are no
    separate zero-fill kernels anymore), so running it into NaN-poisoned buffers must
    produce bitwise the same dKV/dScore as running it into zero-initialized buffers.
    """
    _require_csa_device(ratio)
    compressor = _import_compressor()
    kv, score, ape, cu, cuc, total_true, _ = _make_inputs(lens, d, ratio, coff)
    total_comp = total_true + pad
    _skip_if_bwd_smem_exceeds(ratio, d, coff, total_comp)
    gen = torch.Generator(device="cpu").manual_seed(11)
    go = torch.randn(total_comp, d, generator=gen, dtype=torch.float32).to(torch.bfloat16).cuda()
    total = kv.shape[0] + tok_pad
    kv2 = torch.cat([kv.view(kv.shape[0], -1), torch.randn(tok_pad, coff * d, generator=gen, dtype=torch.float32).to(torch.bfloat16).cuda()])
    score2 = torch.cat([score.view(score.shape[0], -1), torch.randn(tok_pad, coff * d, generator=gen, dtype=torch.float32).to(torch.bfloat16).cuda()])

    bwd = compressor.CSACompressorBackward(
        sample_kv=kv2,
        sample_score=score2,
        sample_ape=ape,
        sample_cu_seqlens=cu,
        sample_cu_seqlens_comp=cuc,
        sample_out=torch.empty(total_comp, d, dtype=torch.bfloat16, device="meta"),
        ratio=ratio,
        coff=coff,
    )
    assert bwd.check_support()
    bwd.compile()

    def run(poison):
        """One backward into poisoned (NaN) or zeroed grad buffers; returns the grads."""
        grad_kv = torch.empty_like(kv2)
        grad_score = torch.empty_like(score2)
        if poison:
            grad_kv.fill_(float("nan"))
            grad_score.fill_(float("nan"))
        else:
            grad_kv.zero_()
            grad_score.zero_()
        grad_ape = torch.zeros_like(ape)
        bwd.execute(kv2, score2, ape, cu, cuc, go, grad_kv, grad_score, grad_ape)
        torch.cuda.synchronize()
        return grad_kv, grad_score, grad_ape

    gkv_ref, gs_ref, gape_ref = run(poison=False)
    gkv_nan, gs_nan, gape_nan = run(poison=True)
    assert not torch.isnan(gkv_nan).any(), "unwritten dKV slots survived (NaN canary)"
    assert not torch.isnan(gs_nan).any(), "unwritten dScore slots survived (NaN canary)"
    assert torch.equal(gkv_nan, gkv_ref)
    assert torch.equal(gs_nan, gs_ref)
    assert torch.allclose(gape_nan, gape_ref, rtol=0, atol=1e-3)

    # And the zero-slot pattern matches autograd: never-consumed slots are exact zeros,
    # exactly as the fp32 eager reference computes them (bitwise at ratio {2, 4}, tolerance
    # at ratio=128 — the zero slots themselves are exact in both). (The fused backward
    # ignores incoming gradients on static-capacity padding rows by design, so the
    # eager reference runs with those rows zeroed.)
    go_ref = go.clone()
    go_ref[total_true:] = 0
    r_fp32 = _run_eager(
        kv2.view(total, 1, -1),
        score2.view(total, 1, -1),
        ape,
        cu,
        cuc,
        total_comp,
        ratio,
        d,
        coff,
        go_ref.view(total_comp, 1, d),
        mode="fp32",
    )
    _assert_grads_vs_fp32(gkv_nan.view_as(r_fp32[1]), gs_nan.view_as(r_fp32[2]), r_fp32[1], r_fp32[2], ratio)

    # The zero-owned classes themselves must be EXACT zeros, not merely within the
    # ratio=128 tolerance (a deterministic small nonzero written into a never-consumed
    # slot would otherwise pass). The mask is sanity-checked against the eager
    # reference first: autograd produces exact zeros on precisely these slots.
    mask = _never_consumed_mask(lens, total, d, ratio, coff).cuda()
    assert (r_fp32[1].view(total, -1)[mask] == 0).all(), "mask does not match the eager zero slots (dKV)"
    assert (r_fp32[2].view(total, -1)[mask] == 0).all(), "mask does not match the eager zero slots (dScore)"
    assert (gkv_nan.view(total, -1)[mask] == 0).all(), "never-consumed dKV slots must be exact zeros"
    assert (gs_nan.view(total, -1)[mask] == 0).all(), "never-consumed dScore slots must be exact zeros"


# ---------------------------------------------------------------------------
# Deterministic mode
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize(
    "deterministic,d,threshold,upper",
    [
        (False, 128, 8192, None),
        (False, 512, 4096, 5121),
        (True, 128, 4096, None),
        (True, 512, 2048, None),
    ],
)
def test_sm90_ratio2_backward_schedule_boundaries(monkeypatch, deterministic, d, threshold, upper):
    """SM90 ratio-2 plans select only the measured 8/16-row capacity buckets."""
    _require_csa_device(2)
    compressor = _import_compressor()
    from cudnn.csa.compressor import api as compressor_api
    from cudnn.csa.compressor.compressor_sm100 import _bwd_rows, _validate_bwd_rows, bwd_dape_workspace_bytes

    assert _bwd_rows(2, deterministic, threshold - 1, d, coff=2, is_sm90=True) == 8
    assert _bwd_rows(2, deterministic, threshold, d, coff=2, is_sm90=True) == 16
    assert _bwd_rows(2, deterministic, threshold * 4, d, coff=2, is_sm90=True) == (8 if upper else 16)
    if upper is not None:
        assert _bwd_rows(2, deterministic, upper - 1, d, coff=2, is_sm90=True) == 16
        assert _bwd_rows(2, deterministic, upper, d, coff=2, is_sm90=True) == 8
    assert _bwd_rows(2, deterministic, 0, d, coff=2, is_sm90=True) == 8
    # The tuning is deliberately SM90-only and restricted to measured coff/head dims.
    assert _bwd_rows(2, deterministic, threshold, d, coff=2, is_sm90=False) == 8
    assert _bwd_rows(2, deterministic, threshold, 256, coff=2, is_sm90=True) == 8
    assert _bwd_rows(2, deterministic, threshold, d, coff=1, is_sm90=True) == 8
    with pytest.raises(ValueError, match="rows_per_cta must be one of"):
        _validate_bwd_rows(12)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    below = compressor.CSACompressorBackward(
        **_meta_samples(total=2, total_comp=threshold - 1, d=d, ratio=2, coff=2),
        ratio=2,
        coff=2,
        deterministic=deterministic,
    )
    assert below.check_support()
    assert below._rows_per_cta == 8
    plan = compressor.CSACompressorBackward(
        **_meta_samples(total=2, total_comp=threshold, d=d, ratio=2, coff=2),
        ratio=2,
        coff=2,
        deterministic=deterministic,
    )
    assert plan.check_support()
    assert plan._rows_per_cta == 16
    compiled_rows = []
    launched_rows = []
    monkeypatch.setattr(compressor_api, "precompile_bwd", lambda *args, **kwargs: compiled_rows.append(kwargs["rows_per_cta"]))
    monkeypatch.setattr(compressor_api, "run_bwd", lambda *args, **kwargs: launched_rows.append(kwargs["rows_per_cta"]))
    kv = torch.empty(2, 2 * d, dtype=torch.bfloat16, device="cuda")
    score = torch.empty_like(kv)
    ape = torch.empty(2, 2 * d, dtype=torch.float32, device="cuda")
    cu = torch.zeros(3, dtype=torch.int32, device="cuda")
    cuc = torch.zeros_like(cu)
    grad_out = torch.empty(threshold, d, dtype=torch.bfloat16, device="cuda")
    grad_kv = torch.empty_like(kv)
    grad_score = torch.empty_like(score)
    grad_ape = torch.empty_like(ape)
    workspace = torch.empty(plan.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda") if deterministic else None

    def capability_must_not_be_queried(*args, **kwargs):
        raise AssertionError("prepared compile/execute must use the plan-bound schedule")

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability_must_not_be_queried)
    plan.compile()
    assert compiled_rows == [16]
    plan.execute(kv, score, ape, cu, cuc, grad_out, grad_kv, grad_score, grad_ape, workspace=workspace)
    assert launched_rows == [16]
    if deterministic:
        assert plan.scratch_workspace_bytes() == bwd_dape_workspace_bytes(threshold, 2, d, 2, rows_per_cta=16)
    else:
        assert plan.scratch_workspace_bytes() == 0

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    sm100_plan = compressor.CSACompressorBackward(
        **_meta_samples(total=2, total_comp=threshold, d=d, ratio=2, coff=2),
        ratio=2,
        coff=2,
        deterministic=deterministic,
    )
    assert sm100_plan.check_support()
    assert sm100_plan._rows_per_cta == 8

    if upper is not None:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
        below_upper = compressor.CSACompressorBackward(
            **_meta_samples(total=2, total_comp=upper - 1, d=d, ratio=2, coff=2),
            ratio=2,
            coff=2,
            deterministic=deterministic,
        )
        assert below_upper.check_support()
        assert below_upper._rows_per_cta == 16
        at_upper = compressor.CSACompressorBackward(
            **_meta_samples(total=2, total_comp=upper, d=d, ratio=2, coff=2),
            ratio=2,
            coff=2,
            deterministic=deterministic,
        )
        assert at_upper.check_support()
        assert at_upper._rows_per_cta == 8


@pytest.mark.L0
@pytest.mark.parametrize("deterministic", [False, True])
def test_sm90_ratio2_empty_plan_keeps_base_schedule(monkeypatch, deterministic):
    """An empty prepared capacity keeps the base schedule and needs no workspace."""
    _require_csa_device(2)
    compressor = _import_compressor()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    plan = compressor.CSACompressorBackward(
        **_meta_samples(total=2, total_comp=0, d=128, ratio=2, coff=2),
        ratio=2,
        coff=2,
        deterministic=deterministic,
    )
    assert plan.check_support()
    assert plan._rows_per_cta == 8
    assert plan.scratch_workspace_bytes() == 0


@pytest.mark.L0
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("d,coff", [(256, 2), (128, 1)], ids=["d256", "coff1"])
def test_sm90_ratio2_unmeasured_plan_keeps_base_schedule(monkeypatch, deterministic, d, coff):
    """Unmeasured head-dimension/coff plans never inherit the tuned artifact."""
    _require_csa_device(2)
    compressor = _import_compressor()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    plan = compressor.CSACompressorBackward(
        **_meta_samples(total=2, total_comp=16384, d=d, ratio=2, coff=coff),
        ratio=2,
        coff=coff,
        deterministic=deterministic,
    )
    assert plan.check_support()
    assert plan._rows_per_cta == 8


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("nb_total,expected_rows", [(65535, 8), (65536, 24)])
def test_ratio4_deterministic_workspace_includes_hierarchical_stage(nb_total, expected_rows):
    """Ratio 4 reserves disjoint producer and stage-1 planes."""
    from cudnn.csa.compressor.compressor_sm100 import _bwd_rows, bwd_dape_workspace_bytes

    ratio, d, coff = 4, 128, 1
    rows_per_cta = _bwd_rows(ratio, True, nb_total)
    assert rows_per_cta == expected_rows
    npartials = (nb_total + rows_per_cta - 1) // rows_per_cta
    nelems = ratio * coff * d
    ngroups = (npartials + 31) // 32
    assert bwd_dape_workspace_bytes(nb_total, ratio, d, coff) == (npartials + ngroups) * nelems * 4


@pytest.mark.L0
def test_ratio4_deterministic_compile_cache_separates_long_schedule(monkeypatch):
    """Plan compilation keeps the short and long producer schedules distinct."""
    _require_csa_device()
    compressor = _import_compressor()
    from cudnn.csa.compressor import compressor_sm100

    compiled = {}
    compiled_rows = []

    def fake_compile(key, args, ratio, d, coff, rows_per_cta, deterministic=False):
        compiled_rows.append(rows_per_cta)
        compiled[key] = object()
        return compiled[key]

    def fake_reduce(device, split=False):
        compiled[("dape_reduce", bool(split), device.index)] = object()

    monkeypatch.setattr(compressor_sm100, "_COMPILED", compiled)
    monkeypatch.setattr(compressor_sm100, "_compile_bwd", fake_compile)
    monkeypatch.setattr(compressor_sm100, "precompile_dape_reduce", fake_reduce)

    d, ratio, coff = 128, 4, 1
    kv, score, ape, cu, cuc, _, _ = _make_inputs([ratio], d, ratio, coff)
    for total_comp in (65535, 65536, 65535):
        plan = compressor.CSACompressorBackward(
            sample_kv=kv.view(kv.shape[0], -1),
            sample_score=score.view(score.shape[0], -1),
            sample_ape=ape,
            sample_cu_seqlens=cu,
            sample_cu_seqlens_comp=cuc,
            sample_out=torch.empty(total_comp, d, dtype=torch.bfloat16, device="meta"),
            ratio=ratio,
            coff=coff,
            deterministic=True,
        )
        assert plan.check_support()
        plan.compile()

    assert compiled_rows == [8, 24]


@pytest.mark.L0
def test_generic_compile_cache_ignores_packed_runtime_extents(monkeypatch):
    """Packed totals and segment distributions reuse each bounded artifact."""
    _require_csa_device()
    compressor = _import_compressor()
    from cudnn.csa.compressor import compressor_sm100

    compiled = {}
    observed = []

    def fake_compile_fwd(key, args, ratio, d, coff):
        observed.append(("fwd", ratio, d, coff))
        compiled[key] = object()
        return compiled[key]

    def fake_compile_bwd(key, args, ratio, d, coff, rows_per_cta, deterministic=False):
        observed.append(("bwd", ratio, d, coff, rows_per_cta, bool(deterministic)))
        compiled[key] = object()
        return compiled[key]

    def fake_reduce(device, split=False):
        key = ("dape_reduce", bool(split), device.index)
        if key not in compiled:
            observed.append(("reduce", bool(split)))
            compiled[key] = object()

    monkeypatch.setattr(compressor_sm100, "_COMPILED", compiled)
    monkeypatch.setattr(compressor_sm100, "_compile_fwd", fake_compile_fwd)
    monkeypatch.setattr(compressor_sm100, "_compile_bwd", fake_compile_bwd)
    monkeypatch.setattr(compressor_sm100, "precompile_dape_reduce", fake_reduce)

    ratio, d, coff = 4, 128, 1
    for lens in ([4], [5, 7], [129, 63, 1]):
        kv, score, ape, cu, cuc, total_comp, _ = _make_inputs(lens, d, ratio, coff)
        samples = dict(
            sample_kv=kv.view(kv.shape[0], -1),
            sample_score=score.view(score.shape[0], -1),
            sample_ape=ape,
            sample_cu_seqlens=cu,
            sample_cu_seqlens_comp=cuc,
            sample_out=torch.empty(total_comp, d, dtype=torch.bfloat16, device="meta"),
            ratio=ratio,
            coff=coff,
        )
        plans = (
            compressor.CSACompressorForward(**samples),
            compressor.CSACompressorBackward(**samples),
            compressor.CSACompressorBackward(**samples, deterministic=True),
        )
        for plan in plans:
            assert plan.check_support()
            plan.compile()

    assert observed == [
        ("fwd", 4, 128, 1),
        ("bwd", 4, 128, 1, 8, False),
        ("bwd", 4, 128, 1, 8, True),
        ("reduce", True),
    ]


@pytest.mark.L0
def test_ratio4_long_deterministic_schedule_matches_reference():
    """The first 24-row bucket is deterministic and keeps the gradient contract."""
    _require_csa_device()
    compressor = _import_compressor()
    lens = [1024, 3072, 8192, 16384, 32768, 65536, 135168]
    ratio, d, coff = 4, 128, 1
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs(lens, d, ratio, coff)
    assert total_comp == 65536

    def run():
        return compressor.csa_compressor_backward_wrapper(
            kv.view(kv.shape[0], -1),
            score.view(score.shape[0], -1),
            ape,
            cu,
            cuc,
            go.view(total_comp, d),
            ratio=ratio,
            head_dim=d,
            coff=coff,
            deterministic=True,
        )

    first = run()
    second = run()
    torch.cuda.synchronize()
    for name in ("grad_kv", "grad_score", "grad_ape"):
        assert torch.equal(first[name], second[name]), name

    reference = _run_eager(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, go, mode="fp32")
    assert torch.equal(first["grad_kv"].view_as(reference[1]), reference[1])
    assert torch.equal(first["grad_score"].view_as(reference[2]), reference[2])
    assert (first["grad_ape"] - reference[3]).abs().max().item() <= 1e-3


@pytest.mark.L0
@pytest.mark.parametrize("coff", [1, 2])
def test_backward_rejects_deterministic_mode(coff):
    """The backward raises under torch.use_deterministic_algorithms (dAPE fp32 atomics)."""
    _require_csa_device()
    compressor = _import_compressor()
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs([512, 256], 128, 4, coff)
    total = kv.shape[0]
    # Forward is deterministic and keeps working.
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        out = compressor.csa_compressor_forward_wrapper(
            kv.view(total, -1), score.view(total, -1), ape, cu, cuc, ratio=4, head_dim=128, coff=coff, total_comp=total_comp
        )["out"]
        assert out.shape == (total_comp, 128)
        with pytest.raises(RuntimeError, match="not deterministic"):
            compressor.csa_compressor_backward_wrapper(
                kv.view(total, -1), score.view(total, -1), ape, cu, cuc, go.view(total_comp, 128), ratio=4, head_dim=128, coff=coff
            )
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)


@pytest.mark.L0
@pytest.mark.parametrize("coff", [1, 2])
def test_backward_warns_in_warn_only_deterministic_mode(coff):
    """warn_only deterministic mode warns (torch semantics) and still runs the backward."""
    _require_csa_device()
    compressor = _import_compressor()
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs([512, 256], 128, 4, coff)
    r_ref = _run_fused(kv, score, ape, cu, cuc, total_comp, 4, 128, coff, go)
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        with pytest.warns(RuntimeWarning, match="not deterministic") as record:
            grads = compressor.csa_compressor_backward_wrapper(
                kv.view(kv.shape[0], -1), score.view(score.shape[0], -1), ape, cu, cuc, go.view(total_comp, 128), ratio=4, head_dim=128, coff=coff
            )
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
    # Exactly ONE warning on the wrapper path: execute() is the single check point
    # (the wrapper does not duplicate it).
    det_warnings = [w for w in record if issubclass(w.category, RuntimeWarning) and "not deterministic" in str(w.message)]
    assert len(det_warnings) == 1, f"expected exactly one deterministic-mode warning, got {len(det_warnings)}"
    assert torch.equal(grads["grad_kv"].view_as(r_ref[1]), r_ref[1])
    assert torch.equal(grads["grad_score"].view_as(r_ref[2]), r_ref[2])


@pytest.mark.L0
@pytest.mark.parametrize(
    "lens,d,ratio,coff",
    [
        pytest.param([1023, 509], 128, 2, 2, id="generic-r2-c2"),
        pytest.param([1023, 2048, 509], 128, 4, 1, id="generic-c1"),
        pytest.param([1023, 2048, 509], 128, 4, 2, id="generic-c2"),
        pytest.param([260], 65, 4, 2, id="generic-odd-d"),
        pytest.param([1023, 2048, 509], 128, 128, 1, id="r128-c1"),
        pytest.param([1023, 2048, 509], 128, 128, 2, id="r128-c2"),
        pytest.param([8192], 512, 128, 2, id="r128-d512-c2"),
    ],
)
def test_backward_deterministic_dape(lens, d, ratio, coff):
    """The opt-in path is bitwise deterministic, accurate, and accepted by torch's strict mode."""
    _require_csa_device(ratio)
    compressor = _import_compressor()
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs(lens, d, ratio, coff)
    _skip_if_bwd_smem_exceeds(ratio, d, coff, total_comp)
    r_fp32 = _run_eager(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, go, mode="fp32")

    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        runs = [
            compressor.csa_compressor_backward_wrapper(
                kv.view(kv.shape[0], -1),
                score.view(score.shape[0], -1),
                ape,
                cu,
                cuc,
                go.view(total_comp, d),
                ratio=ratio,
                head_dim=d,
                coff=coff,
                deterministic=True,
            )
            for _ in range(3)
        ]
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
    torch.cuda.synchronize()

    for other in runs[1:]:
        assert torch.equal(runs[0]["grad_kv"], other["grad_kv"])
        assert torch.equal(runs[0]["grad_score"], other["grad_score"])
        assert torch.equal(runs[0]["grad_ape"], other["grad_ape"])
    _assert_grads_vs_fp32(
        runs[0]["grad_kv"].view_as(r_fp32[1]),
        runs[0]["grad_score"].view_as(r_fp32[2]),
        r_fp32[1],
        r_fp32[2],
        ratio,
    )
    assert (runs[0]["grad_ape"] - r_fp32[3]).abs().max().item() <= 1e-3


@pytest.mark.L0
@pytest.mark.parametrize("ratio,coff", [(4, 2), (128, 1)])
def test_backward_deterministic_workspace_contract(ratio, coff):
    """The class API requires honest caller-owned scratch and fully overwrites dAPE."""
    _require_csa_device(ratio)
    compressor = _import_compressor()
    d = 128
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs([1023, 509], d, ratio, coff)
    total = kv.shape[0]
    kv2, score2, go2 = kv.view(total, -1), score.view(total, -1), go.view(total_comp, d)
    bwd = compressor.CSACompressorBackward(
        sample_kv=kv2,
        sample_score=score2,
        sample_ape=ape,
        sample_cu_seqlens=cu,
        sample_cu_seqlens_comp=cuc,
        sample_out=torch.empty(total_comp, d, dtype=torch.bfloat16, device="meta"),
        ratio=ratio,
        coff=coff,
        deterministic=True,
    )
    assert bwd.check_support()
    bwd.compile()
    required = bwd.scratch_workspace_bytes()
    assert required > 0 and required % 4 == 0

    grad_kv = torch.empty_like(kv2)
    grad_score = torch.empty_like(score2)
    grad_ape = torch.full_like(ape, float("nan"))
    with pytest.raises(ValueError, match="workspace is required"):
        bwd.execute(kv2, score2, ape, cu, cuc, go2, grad_kv, grad_score, grad_ape)
    with pytest.raises(ValueError, match="need"):
        bwd.execute(
            kv2,
            score2,
            ape,
            cu,
            cuc,
            go2,
            grad_kv,
            grad_score,
            grad_ape,
            workspace=torch.empty(required - 1, dtype=torch.uint8, device="cuda"),
        )
    with pytest.raises(ValueError, match="contiguous uint8"):
        bwd.execute(
            kv2,
            score2,
            ape,
            cu,
            cuc,
            go2,
            grad_kv,
            grad_score,
            grad_ape,
            workspace=torch.empty(1, dtype=torch.float32, device="cuda"),
        )
    with pytest.raises(ValueError, match="aligned"):
        bwd.execute(
            kv2,
            score2,
            ape,
            cu,
            cuc,
            go2,
            grad_kv,
            grad_score,
            grad_ape,
            workspace=torch.empty(required + 1, dtype=torch.uint8, device="cuda")[1:],
        )

    workspace = torch.empty(required, dtype=torch.uint8, device="cuda")
    bwd.execute(kv2, score2, ape, cu, cuc, go2, grad_kv, grad_score, grad_ape, workspace=workspace)
    torch.cuda.synchronize()
    assert not torch.isnan(grad_ape).any(), "deterministic reduction must overwrite every dAPE element"
    first = grad_ape.clone()
    grad_ape.fill_(float("nan"))
    bwd.execute(kv2, score2, ape, cu, cuc, go2, grad_kv, grad_score, grad_ape, workspace=workspace)
    torch.cuda.synchronize()
    assert torch.equal(grad_ape, first)

    # Reject overlap by byte range before any compiled consumer runs, but allow two
    # disjoint slices of the same allocation (shared storage is not itself aliasing).
    original_kernel = bwd._compiled_kernel
    called = False

    def fake_kernel(*_args):
        nonlocal called
        called = True

    bwd._compiled_kernel = fake_kernel
    ape_bytes = ape.numel() * ape.element_size()
    alias_backing = torch.empty(required, dtype=torch.uint8, device="cuda")
    alias_grad_ape = alias_backing[:ape_bytes].view(torch.float32).view_as(ape)
    with pytest.raises(ValueError, match="must not overlap grad_ape"):
        bwd.execute(kv2, score2, ape, cu, cuc, go2, grad_kv, grad_score, alias_grad_ape, workspace=alias_backing)
    assert not called

    disjoint_backing = torch.empty(required + ape_bytes, dtype=torch.uint8, device="cuda")
    disjoint_grad_ape = disjoint_backing[required:].view(torch.float32).view_as(ape)
    bwd.execute(
        kv2,
        score2,
        ape,
        cu,
        cuc,
        go2,
        grad_kv,
        grad_score,
        disjoint_grad_ape,
        workspace=disjoint_backing[:required],
    )
    assert called
    bwd._compiled_kernel = original_kernel


@pytest.mark.L0
@pytest.mark.parametrize("lens", [[8], [2]], ids=["nonempty", "empty"])
def test_backward_atomic_rejects_workspace_before_launch(monkeypatch, lens):
    """An atomic plan rejects deterministic scratch before launch or stream recording."""
    _require_csa_device()
    compressor = _import_compressor()
    d, ratio, coff = 128, 4, 2
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs(lens, d, ratio, coff)
    total = kv.shape[0]
    kv2, score2, go2 = kv.view(total, -1), score.view(total, -1), go.view(total_comp, d)
    bwd = compressor.CSACompressorBackward(
        sample_kv=kv2,
        sample_score=score2,
        sample_ape=ape,
        sample_cu_seqlens=cu,
        sample_cu_seqlens_comp=cuc,
        sample_out=torch.empty(total_comp, d, dtype=torch.bfloat16, device="meta"),
        ratio=ratio,
        coff=coff,
        deterministic=False,
    )
    assert bwd.check_support()
    calls = []
    monkeypatch.setattr(bwd, "_compiled_kernel", lambda *_args: calls.append("kernel"))
    monkeypatch.setattr(bwd, "_record_streams", lambda *_args: calls.append("record_streams"))

    with pytest.raises(ValueError, match="atomic dAPE path"):
        bwd.execute(
            kv2,
            score2,
            ape,
            cu,
            cuc,
            go2,
            torch.empty_like(kv2),
            torch.empty_like(score2),
            torch.zeros_like(ape),
            workspace=torch.empty(1, dtype=torch.uint8, device="cuda"),
        )
    assert calls == []


@pytest.mark.L0
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "ratio,coff",
    [
        pytest.param(2, 2, id="r2-c2"),
        pytest.param(4, 1, id="sm90-primary-r4-c1"),
        pytest.param(4, 2, id="r4-c2"),
        pytest.param(128, 2, id="r128-c2"),
    ],
)
def test_backward_deterministic_cuda_graph_replay_overwrites_dape(ratio, coff):
    """Class-API graph replays overwrite dAPE; no external zero-fill is required."""
    _require_csa_device(ratio)
    compressor = _import_compressor()
    d = 128
    kv, score, ape, cu, cuc, total_true, go = _make_inputs([1023, 509], d, ratio, coff)
    total_comp = total_true + 8
    go_capacity = torch.zeros(total_comp, 1, d, dtype=torch.bfloat16, device="cuda")
    go_capacity[:total_true] = go
    go = go_capacity
    total = kv.shape[0]
    kv2, score2, go2 = kv.view(total, -1), score.view(total, -1), go.view(total_comp, d)
    bwd = compressor.CSACompressorBackward(
        sample_kv=kv2,
        sample_score=score2,
        sample_ape=ape,
        sample_cu_seqlens=cu,
        sample_cu_seqlens_comp=cuc,
        sample_out=torch.empty(total_comp, d, dtype=torch.bfloat16, device="meta"),
        ratio=ratio,
        coff=coff,
        deterministic=True,
    )
    assert bwd.check_support()
    bwd.compile()
    workspace = torch.empty(bwd.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda")
    grad_kv = torch.empty_like(kv2)
    grad_score = torch.empty_like(score2)
    grad_ape = torch.empty_like(ape)

    bwd.execute(kv2, score2, ape, cu, cuc, go2, grad_kv, grad_score, grad_ape, workspace=workspace)
    torch.cuda.synchronize()
    reference = {"grad_kv": grad_kv.clone(), "grad_score": grad_score.clone(), "grad_ape": grad_ape.clone()}
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            bwd.execute(kv2, score2, ape, cu, cuc, go2, grad_kv, grad_score, grad_ape, workspace=workspace)
        workspace.fill_(0xA5)
        grad_kv.fill_(float("nan"))
        grad_score.fill_(float("nan"))
        grad_ape.fill_(float("nan"))
        graph.replay()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(grad_kv, reference["grad_kv"])
        assert torch.equal(grad_score, reference["grad_score"])
        assert torch.equal(grad_ape, reference["grad_ape"])
    finally:
        graph.reset()


@pytest.mark.L0
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_backward_deterministic_execute_allocates_nothing_and_never_synchronizes():
    """Warm class execution uses only caller buffers and never blocks the host."""
    _require_csa_device()
    compressor = _import_compressor()
    d, ratio, coff = 128, 4, 2
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs([1023, 509], d, ratio, coff)
    total = kv.shape[0]
    kv2, score2, go2 = kv.view(total, -1), score.view(total, -1), go.view(total_comp, d)
    bwd = compressor.CSACompressorBackward(
        sample_kv=kv2,
        sample_score=score2,
        sample_ape=ape,
        sample_cu_seqlens=cu,
        sample_cu_seqlens_comp=cuc,
        sample_out=torch.empty(total_comp, d, dtype=torch.bfloat16, device="meta"),
        ratio=ratio,
        coff=coff,
        deterministic=True,
    )
    assert bwd.check_support()
    bwd.compile()
    workspace = torch.empty(bwd.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda")
    grad_kv = torch.empty_like(kv2)
    grad_score = torch.empty_like(score2)
    grad_ape = torch.empty_like(ape)

    def execute():
        bwd.execute(kv2, score2, ape, cu, cuc, go2, grad_kv, grad_score, grad_ape, workspace=workspace)

    execute()  # populate the cached CuTe-DSL launchers before accounting
    torch.cuda.synchronize()
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    sync_debug_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(3):
            execute()
    finally:
        torch.cuda.set_sync_debug_mode(sync_debug_mode)
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
    assert torch.isfinite(grad_ape).all()


@pytest.mark.L0
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_backward_deterministic_wrapper_cuda_graph_retains_internal_workspace():
    """Captured wrapper scratch survives local-reference release, GC, and allocator churn."""
    _require_csa_device()
    compressor = _import_compressor()
    d, ratio, coff = 128, 4, 2
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs([1023, 509], d, ratio, coff)
    total = kv.shape[0]
    kv2, score2, go2 = kv.view(total, -1), score.view(total, -1), go.view(total_comp, d)

    def execute():
        return compressor.csa_compressor_backward_wrapper(
            kv2,
            score2,
            ape,
            cu,
            cuc,
            go2,
            ratio=ratio,
            head_dim=d,
            coff=coff,
            deterministic=True,
        )

    expected = execute()  # compile and populate both cached launchers before capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            captured = execute()

        # The wrapper's workspace is intentionally not returned. Prove that dropping
        # its local owner cannot make the captured raw pointer available for reuse.
        gc.collect()
        junk = [torch.full((256 * 1024,), 0xA5, dtype=torch.uint8, device="cuda") for _ in range(8)]
        graph.replay()
        graph.replay()
        torch.cuda.synchronize()
        for name in ("grad_kv", "grad_score", "grad_ape"):
            assert torch.equal(captured[name], expected[name])

        # Replays must read current input storage, not values retained at capture.
        go2.copy_(torch.randn_like(go2))
        graph.replay()
        torch.cuda.synchronize()
        expected_changed = execute()
        torch.cuda.synchronize()
        for name in ("grad_kv", "grad_score", "grad_ape"):
            assert torch.equal(captured[name], expected_changed[name])
        assert junk  # retain churn allocations until every replay has completed
    finally:
        graph.reset()


# ---------------------------------------------------------------------------
# CUDA graph capture
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("coff", [1, 2])
def test_cuda_graph_capture(coff):
    """Warmup -> capture fwd+bwd -> replay; JIT under capture raises a clear error."""
    _require_csa_device()
    compressor = _import_compressor()
    ratio, d = 4, 128
    lens = [512, 256]
    kv, score, ape, cu, cuc, total_true, _ = _make_inputs(lens, d, ratio, coff)
    capacity = total_true + 8  # static capacity, as with CUDA-graph static shapes
    total = kv.shape[0]

    kv_s = kv.view(total, -1).clone()
    score_s = score.view(total, -1).clone()
    ape_s = ape.clone()
    go_s = torch.zeros(capacity, d, device="cuda", dtype=torch.bfloat16)
    go_s[:total_true] = torch.randn(total_true, d, device="cuda").to(torch.bfloat16)

    def _fused_fwd_bwd():
        """One fused forward + backward over the static-capacity buffers."""
        out = compressor.csa_compressor_forward_wrapper(kv_s, score_s, ape_s, cu, cuc, ratio=ratio, head_dim=d, coff=coff, total_comp=capacity)["out"]
        grads = compressor.csa_compressor_backward_wrapper(kv_s, score_s, ape_s, cu, cuc, go_s, ratio=ratio, head_dim=d, coff=coff)
        return out, grads

    # One warmup per configuration on a side stream (JIT-compiles both kernels).
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _fused_fwd_bwd()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_c, grads_c = _fused_fwd_bwd()
    gkv_c, gscore_c, gape_c = grads_c["grad_kv"], grads_c["grad_score"], grads_c["grad_ape"]

    # Replay on the same data must reproduce the direct (non-captured) fused results
    # bitwise on forward/dKV/dScore.
    graph.replay()
    torch.cuda.synchronize()
    ref_out, ref_grads = _fused_fwd_bwd()
    torch.cuda.synchronize()
    assert torch.equal(out_c, ref_out)
    assert torch.equal(gkv_c, ref_grads["grad_kv"])
    assert torch.equal(gscore_c, ref_grads["grad_score"])
    assert torch.allclose(gape_c, ref_grads["grad_ape"], rtol=0, atol=1e-3)

    # Replay with new data and a SMALLER device-side true row count (the fixed capacity
    # stays static, cu/cuc contents change) -- the graph-replayed gradients must match
    # the fp32 eager reference bitwise on dKV/dScore.
    lens2 = [384, 128]
    kv2, score2, ape2, cu2, cuc2, total2, _ = _make_inputs(lens2, d, ratio, coff, seed=99)
    n2 = sum(lens2)
    kv_s.zero_()
    score_s.zero_()
    kv_s[:n2] = kv2.view(n2, -1)
    score_s[:n2] = score2.view(n2, -1)
    ape_s.copy_(ape2)
    cu.copy_(cu2)
    cuc.copy_(cuc2)
    go_s.zero_()
    go_s[:total2] = torch.randn(total2, d, device="cuda").to(torch.bfloat16)
    graph.replay()
    torch.cuda.synchronize()
    r_fp32 = _run_eager(
        kv_s.view(-1, 1, coff * d),
        score_s.view(-1, 1, coff * d),
        ape_s,
        cu,
        cuc,
        capacity,
        ratio,
        d,
        coff,
        go_s.view(capacity, 1, d),
        mode="fp32",
    )
    assert torch.equal(gkv_c.view_as(r_fp32[1]), r_fp32[1])
    assert torch.equal(gscore_c.view_as(r_fp32[2]), r_fp32[2])
    # The narrowed replay is checked on ALL FOUR outputs, not just dKV/dScore:
    # forward vs eager (contract tolerance), dAPE vs eager (atomics tolerance), and
    # the whole replay vs a direct (non-captured) fused call on the same mutated
    # inputs — bitwise on forward/dKV/dScore.
    out_view = out_c.view_as(r_fp32[0])
    assert (out_view[:total2] != r_fp32[0][:total2]).sum().item() <= max(1, int(0.001 * r_fp32[0][:total2].numel()))
    assert (out_view[:total2].float() - r_fp32[0][:total2].float()).abs().max().item() <= 1.6e-2
    assert torch.count_nonzero(out_view[total2:]).item() == 0
    assert (gape_c - r_fp32[3]).abs().max().item() <= 1e-3
    direct_out, direct_grads = _fused_fwd_bwd()
    torch.cuda.synchronize()
    assert torch.equal(out_c, direct_out)
    assert torch.equal(gkv_c, direct_grads["grad_kv"])
    assert torch.equal(gscore_c, direct_grads["grad_score"])

    # A first call for a NEW configuration under capture must raise loudly instead of
    # JIT-compiling (which is not capture-safe). head_dim 192 is used by no other test
    # in this module (and kernels are compiled per (ratio, head_dim, coff)), so this
    # configuration is guaranteed to be uncompiled regardless of test execution order.
    d_new = 192
    kv3 = torch.randn(256, coff * d_new, device="cuda").to(torch.bfloat16)
    score3 = torch.randn(256, coff * d_new, device="cuda").to(torch.bfloat16)
    ape3 = torch.randn(ratio, coff * d_new, device="cuda")
    cu3 = torch.tensor([0, 256], dtype=torch.int32, device="cuda")
    cuc3 = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
    graph2 = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        with torch.cuda.graph(graph2):
            compressor.csa_compressor_forward_wrapper(kv3, score3, ape3, cu3, cuc3, ratio=ratio, head_dim=d_new, coff=coff, total_comp=64)
    # The CUDA context must remain usable after the aborted capture.
    torch.cuda.synchronize()
    probe = torch.ones(8, device="cuda")
    assert probe.sum().item() == 8


@pytest.mark.L0
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_cuda_graph_capture_r128():
    """ratio=128 mirror of test_cuda_graph_capture: warmup -> capture fwd+bwd -> replay.

    The ratio=128 backward's rows_per_cta launch parameter is derived from the static
    row capacity on the host, so capture/replay must reproduce the direct call bitwise
    on forward/dKV/dScore exactly like the ratio=4 path.
    """
    _require_csa_device(128)
    compressor = _import_compressor()
    ratio, d, coff = 128, 128, 1
    lens = [640, 259]  # 5 + 2 blocks, 3-token tail
    kv, score, ape, cu, cuc, total_true, _ = _make_inputs(lens, d, ratio, coff)
    capacity = total_true + 8
    total = kv.shape[0]

    kv_s = kv.view(total, -1).clone()
    score_s = score.view(total, -1).clone()
    ape_s = ape.clone()
    go_s = torch.zeros(capacity, d, device="cuda", dtype=torch.bfloat16)
    go_s[:total_true] = torch.randn(total_true, d, device="cuda").to(torch.bfloat16)

    def _fused_fwd_bwd():
        out = compressor.csa_compressor_forward_wrapper(kv_s, score_s, ape_s, cu, cuc, ratio=ratio, head_dim=d, coff=coff, total_comp=capacity)["out"]
        grads = compressor.csa_compressor_backward_wrapper(kv_s, score_s, ape_s, cu, cuc, go_s, ratio=ratio, head_dim=d, coff=coff)
        return out, grads

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _fused_fwd_bwd()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_c, grads_c = _fused_fwd_bwd()
    gkv_c, gscore_c, gape_c = grads_c["grad_kv"], grads_c["grad_score"], grads_c["grad_ape"]

    graph.replay()
    torch.cuda.synchronize()
    ref_out, ref_grads = _fused_fwd_bwd()
    torch.cuda.synchronize()
    assert torch.equal(out_c, ref_out)
    assert torch.equal(gkv_c, ref_grads["grad_kv"])
    assert torch.equal(gscore_c, ref_grads["grad_score"])
    assert torch.allclose(gape_c, ref_grads["grad_ape"], rtol=0, atol=1e-3)

    # Replay with new data and a SMALLER device-side true row count (the fixed capacity
    # stays static, cu/cuc contents change) -- the graph-replayed gradients must match
    # the fp32 eager reference within the ratio=128 tolerance contract (capture/replay
    # itself stays bitwise vs the direct call, asserted above).
    lens2 = [384, 128]
    kv2, score2, ape2, cu2, cuc2, total2, _ = _make_inputs(lens2, d, ratio, coff, seed=99)
    n2 = sum(lens2)
    kv_s.zero_()
    score_s.zero_()
    kv_s[:n2] = kv2.view(n2, -1)
    score_s[:n2] = score2.view(n2, -1)
    ape_s.copy_(ape2)
    cu.copy_(cu2)
    cuc.copy_(cuc2)
    go_s.zero_()
    go_s[:total2] = torch.randn(total2, d, device="cuda").to(torch.bfloat16)
    graph.replay()
    torch.cuda.synchronize()
    r_fp32 = _run_eager(
        kv_s.view(-1, 1, coff * d),
        score_s.view(-1, 1, coff * d),
        ape_s,
        cu,
        cuc,
        capacity,
        ratio,
        d,
        coff,
        go_s.view(capacity, 1, d),
        mode="fp32",
    )
    _assert_grads_vs_fp32(gkv_c.view_as(r_fp32[1]), gscore_c.view_as(r_fp32[2]), r_fp32[1], r_fp32[2], ratio)
    # The narrowed replay is checked on ALL FOUR outputs, not just dKV/dScore:
    # forward vs eager (contract tolerance), dAPE vs eager (atomics tolerance), and
    # the whole replay vs a direct (non-captured) fused call on the same mutated
    # inputs — bitwise on forward/dKV/dScore.
    out_view = out_c.view_as(r_fp32[0])
    assert (out_view[:total2] != r_fp32[0][:total2]).sum().item() <= max(1, int(0.001 * r_fp32[0][:total2].numel()))
    assert (out_view[:total2].float() - r_fp32[0][:total2].float()).abs().max().item() <= 1.6e-2
    assert torch.count_nonzero(out_view[total2:]).item() == 0
    assert (gape_c - r_fp32[3]).abs().max().item() <= 1e-3
    direct_out, direct_grads = _fused_fwd_bwd()
    torch.cuda.synchronize()
    assert torch.equal(out_c, direct_out)
    assert torch.equal(gkv_c, direct_grads["grad_kv"])
    assert torch.equal(gscore_c, direct_grads["grad_score"])


# ---------------------------------------------------------------------------
# check_support boundaries
# ---------------------------------------------------------------------------


def _meta(shape, dtype, stride=None):
    """Metadata-only sample tensor (meta device) for check_support tests."""
    if stride is None:
        stride = []
        acc = 1
        for s in reversed(shape):
            stride.append(acc)
            acc *= s
        stride = tuple(reversed(stride))
    return torch.empty_strided(shape, stride, dtype=dtype, device="meta")


def _meta_samples(
    total=512,
    d=128,
    ratio=4,
    coff=2,
    n_seg=2,
    total_comp=None,
    kv_dtype=torch.bfloat16,
    ape_dtype=torch.float32,
    cu_dtype=torch.int32,
    out_dtype=torch.bfloat16,
    score_shape=None,
    cuc_len=None,
    kv_stride=None,
):
    """Consistent meta-device sample-tensor kwargs, with per-field overrides for negatives."""
    w = coff * d
    if total_comp is None:
        total_comp = total // ratio
    kv = _meta((total, w), kv_dtype, stride=kv_stride)
    score = _meta(score_shape or (total, w), kv_dtype)
    ape = _meta((ratio, w), ape_dtype)
    cu = _meta((n_seg + 1,), cu_dtype)
    cuc = _meta((cuc_len or (n_seg + 1),), cu_dtype)
    out = _meta((total_comp, d), out_dtype)
    return dict(
        sample_kv=kv,
        sample_score=score,
        sample_ape=ape,
        sample_cu_seqlens=cu,
        sample_cu_seqlens_comp=cuc,
        sample_out=out,
    )


@pytest.mark.L0
@pytest.mark.parametrize("ratio", [2, 4])
@pytest.mark.parametrize("coff", [1, 2])
def test_check_support_accepts_envelope(ratio, coff):
    """Metadata-only samples inside the validated envelope pass check_support."""
    _require_csa_device()
    compressor = _import_compressor()
    for cls in (compressor.CSACompressorForward, compressor.CSACompressorBackward):
        api = cls(**_meta_samples(ratio=ratio, coff=coff), ratio=ratio, coff=coff)
        assert api.check_support() is True
        assert api.head_dim == 128 and api.total_tokens == 512 and api.total_comp == 512 // ratio


@pytest.mark.L0
@pytest.mark.parametrize("d", [128, 512])
@pytest.mark.parametrize("coff", [1, 2])
def test_check_support_accepts_envelope_r128(d, coff):
    """ratio=128 envelope: coff {1, 2} x head_dim {128, 512} pass check_support."""
    _require_csa_device(128)
    compressor = _import_compressor()
    for cls in (compressor.CSACompressorForward, compressor.CSACompressorBackward):
        api = cls(**_meta_samples(total=1024, d=d, ratio=128, coff=coff), ratio=128, coff=coff)
        need, limit = _bwd_smem_need_and_limit(128, d, coff, 8)
        if cls is compressor.CSACompressorBackward and need > limit:
            # A device with less per-CTA shared memory than this schedule (cc 12.x for d=512 coff=2) declines it.
            with pytest.raises(NotImplementedError, match="shared memory per CTA"):
                api.check_support()
            continue
        assert api.check_support() is True
        assert api.head_dim == d and api.total_tokens == 1024 and api.total_comp == 8


@pytest.mark.L0
@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "deterministic"])
def test_r128_backward_shared_memory_gate_spares_empty_output(monkeypatch, deterministic):
    """On a device below the ratio=128 backward's per-CTA shared memory, a plan with compressed rows is declined, but an
    empty output (every sequence shorter than the ratio) launches no kernel and still passes check_support."""
    import types

    _require_csa_device(128)
    compressor = _import_compressor()
    from cudnn.csa.compressor import api as csa_api
    from cudnn.csa.compressor.compressor_sm100_r128 import bwd_smem_bytes_r128

    need = bwd_smem_bytes_r128(128, 512, 2, 8)
    monkeypatch.setattr(csa_api, "device_info", lambda index: types.SimpleNamespace(shared_memory_per_block_optin=need - 1))
    empty = compressor.CSACompressorBackward(**_meta_samples(total=2, d=512, ratio=128, coff=2, total_comp=0), ratio=128, coff=2, deterministic=deterministic)
    assert empty.check_support() is True
    rows = compressor.CSACompressorBackward(**_meta_samples(total=1024, d=512, ratio=128, coff=2), ratio=128, coff=2, deterministic=deterministic)
    with pytest.raises(NotImplementedError, match="shared memory per CTA"):
        rows.check_support()


@pytest.mark.L0
@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "deterministic"])
@pytest.mark.parametrize("total_comp,smem_limit", [(0, 1), (64, 101376), (193, 101376), (193, 232448)])
def test_r128_backward_compiles_only_the_validated_schedule(monkeypatch, deterministic, total_comp, smem_limit):
    import types
    from cudnn.csa.compressor import api as csa_api
    from cudnn.csa.compressor.compressor_sm100_r128 import bwd_smem_bytes_r128

    _require_csa_device(128)
    monkeypatch.setattr(csa_api, "device_info", lambda index: types.SimpleNamespace(shared_memory_per_block_optin=smem_limit))
    plan = csa_api.CSACompressorBackward(
        **_meta_samples(total=2, total_comp=total_comp, d=128, ratio=128, coff=2), ratio=128, coff=2, deterministic=deterministic
    )
    compiled = []

    def precompile(ratio, d, coff, device, *, nb_total=None, deterministic=False):
        assert nb_total == total_comp
        assert bwd_smem_bytes_r128(ratio, d, coff, nb_total) <= smem_limit
        compiled.append(nb_total)

    monkeypatch.setattr(csa_api, "precompile_bwd_r128", precompile)
    if total_comp and bwd_smem_bytes_r128(128, 128, 2, total_comp) > smem_limit:
        with pytest.raises(NotImplementedError, match="shared memory per CTA"):
            plan.check_support()
        assert not compiled
    else:
        assert plan.check_support()
        plan.compile()
        plan.compile()
        assert compiled == ([total_comp] if total_comp else [])


@pytest.mark.L0
@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (10, 3), (10, 7)])
def test_check_support_accepts_generic_compressor_capabilities(monkeypatch, capability):
    """The ratio-2/4 architecture gate admits SM90 and SM100-or-newer GPUs."""
    compressor = _import_compressor()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    api = compressor.CSACompressorForward(**_meta_samples(), ratio=4, coff=2)
    assert api.check_support() is True


@pytest.mark.L0
@pytest.mark.parametrize("capability", [(8, 9), (9, 1)])
def test_check_support_rejects_unsupported_compute_capability(monkeypatch, capability):
    """The generic architecture gate rejects devices outside SM90/SM100+."""
    compressor = _import_compressor()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    api = compressor.CSACompressorForward(**_meta_samples(), ratio=4, coff=2)
    with pytest.raises(RuntimeError, match="requires SM90 or compute capability major >= 10"):
        api.check_support()


@pytest.mark.L0
@pytest.mark.parametrize("cls_name", ["CSACompressorForward", "CSACompressorBackward"])
def test_check_support_rejects_ratio128_on_sm90(monkeypatch, cls_name):
    """Keep the SM100-tuned ratio-128 family closed on SM90 until separately gated."""
    compressor = _import_compressor()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    cls = getattr(compressor, cls_name)
    api = cls(**_meta_samples(total=1024, ratio=128, coff=1), ratio=128, coff=1)
    with pytest.raises(RuntimeError, match="ratio 128 is not yet supported on SM90"):
        api.check_support()


@pytest.mark.L0
@pytest.mark.parametrize(
    "kwargs,ctor,match",
    [
        (dict(), dict(ratio=128, coff=3), "ratio=128 supports coff"),
        (dict(), dict(ratio=8, coff=2), "ratio in \\{2, 4, 128\\}"),
        (dict(coff=3), dict(ratio=4, coff=3), "coff in"),
        (dict(), dict(ratio=4, coff=0), "coff in"),
        (dict(ratio=2, coff=3), dict(ratio=2, coff=3), "coff in"),
        (dict(ratio=2), dict(ratio=2, coff=0), "coff in"),
        (dict(kv_dtype=torch.float16), dict(), "kv"),
        (dict(ape_dtype=torch.bfloat16), dict(), "ape"),
        (dict(cu_dtype=torch.int64), dict(), "cu_seqlens"),
        (dict(out_dtype=torch.float32), dict(), "out"),
        (dict(score_shape=(512, 128)), dict(), "score shape"),
        (dict(cuc_len=4), dict(), "B \\+ 1"),
        (dict(total=2**25, d=128), dict(), "int32 flat offsets"),
        (dict(total=4, d=8388482, total_comp=1), dict(), "head_dim"),
        (dict(kv_stride=(512, 2)), dict(), "contiguous"),
        (dict(total=1024, d=96, ratio=128, coff=1), dict(ratio=128, coff=1), "ratio=128 is validated for head_dim"),
        (dict(n_seg=2**30), dict(), "segment count"),
    ],
)
def test_check_support_rejects(kwargs, ctor, match):
    """check_support raises ValueError for configurations outside the envelope."""
    _require_csa_device(ctor.get("ratio", 4))
    compressor = _import_compressor()
    samples = _meta_samples(**kwargs)
    api = compressor.CSACompressorForward(**samples, ratio=ctor.get("ratio", 4), coff=ctor.get("coff", 2))
    with pytest.raises(ValueError, match=match):
        api.check_support()


@pytest.mark.L0
def test_check_support_rejects_cpu_tensors():
    """CPU sample tensors are rejected with a clear error."""
    _require_csa_device()
    compressor = _import_compressor()
    samples = _meta_samples()
    samples["sample_kv"] = torch.empty(512, 256, dtype=torch.bfloat16, device="cpu")
    api = compressor.CSACompressorForward(**samples, ratio=4, coff=2)
    with pytest.raises(ValueError, match="CUDA"):
        api.check_support()


# ---------------------------------------------------------------------------
# Class API vs wrapper equivalence
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("coff", [1, 2])
def test_class_api_matches_wrapper(coff):
    """The explicit class API produces bitwise-identical results to the wrappers."""
    _require_csa_device()
    compressor = _import_compressor()
    ratio, d = 4, 128
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs([1023, 509], d, ratio, coff)
    total = kv.shape[0]
    kv2, score2, go2 = kv.view(total, -1), score.view(total, -1), go.view(total_comp, d)

    r_wrapped = _run_fused(kv, score, ape, cu, cuc, total_comp, ratio, d, coff, go)

    fwd = compressor.CSACompressorForward(
        sample_kv=kv2,
        sample_score=score2,
        sample_ape=ape,
        sample_cu_seqlens=cu,
        sample_cu_seqlens_comp=cuc,
        sample_out=torch.empty(total_comp, d, dtype=torch.bfloat16, device="meta"),
        ratio=ratio,
        coff=coff,
    )
    assert fwd.check_support()
    fwd.compile()
    out = torch.empty(total_comp, d, dtype=torch.bfloat16, device="cuda")
    fwd.execute(kv2, score2, ape, cu, cuc, out)

    bwd = compressor.CSACompressorBackward(
        sample_kv=kv2,
        sample_score=score2,
        sample_ape=ape,
        sample_cu_seqlens=cu,
        sample_cu_seqlens_comp=cuc,
        sample_out=torch.empty(total_comp, d, dtype=torch.bfloat16, device="meta"),
        ratio=ratio,
        coff=coff,
    )
    assert bwd.check_support()
    bwd.compile()
    grad_kv = torch.zeros_like(kv2)
    grad_score = torch.zeros_like(score2)
    grad_ape = torch.zeros_like(ape)
    bwd.execute(kv2, score2, ape, cu, cuc, go2, grad_kv, grad_score, grad_ape)
    torch.cuda.synchronize()

    assert torch.equal(out.view_as(r_wrapped[0]), r_wrapped[0])
    assert torch.equal(grad_kv.view_as(r_wrapped[1]), r_wrapped[1])
    assert torch.equal(grad_score.view_as(r_wrapped[2]), r_wrapped[2])
    assert torch.allclose(grad_ape, r_wrapped[3], rtol=0, atol=1e-3)


@pytest.mark.L0
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_backward_grad_ape_zeroing_contract():
    """grad_ape ownership: the kernel only ACCUMULATES, so the class-API caller must
    re-zero grad_ape before every execute and before every CUDA-graph replay that
    reuses the buffer. The high-level wrapper allocates a fresh zeroed buffer per call
    (and its zero-fill is captured with the kernel, so wrapper replays re-zero)."""
    _require_csa_device(128)
    compressor = _import_compressor()
    ratio, d, coff = 128, 128, 1
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs([640, 259], d, ratio, coff)
    total = kv.shape[0]
    kv2, score2, go2 = kv.view(total, -1), score.view(total, -1), go.view(total_comp, d)

    bwd = compressor.CSACompressorBackward(
        sample_kv=kv2,
        sample_score=score2,
        sample_ape=ape,
        sample_cu_seqlens=cu,
        sample_cu_seqlens_comp=cuc,
        sample_out=torch.empty(total_comp, d, dtype=torch.bfloat16, device="meta"),
        ratio=ratio,
        coff=coff,
    )
    assert bwd.check_support()
    bwd.compile()
    grad_kv = torch.empty_like(kv2)
    grad_score = torch.empty_like(score2)

    # Single-run reference (also warms the launch path up for the capture below).
    ref = torch.zeros_like(ape)
    bwd.execute(kv2, score2, ape, cu, cuc, go2, grad_kv, grad_score, ref)
    torch.cuda.synchronize()

    # Two executes WITHOUT re-zeroing accumulate (the documented sharp edge).
    acc = torch.zeros_like(ape)
    bwd.execute(kv2, score2, ape, cu, cuc, go2, grad_kv, grad_score, acc)
    bwd.execute(kv2, score2, ape, cu, cuc, go2, grad_kv, grad_score, acc)
    torch.cuda.synchronize()
    assert torch.allclose(acc, 2 * ref, rtol=0, atol=2e-3)

    # Graph replays of a captured class-API execute accumulate the same way: the
    # zero-fill happened BEFORE capture, so it is not part of the graph.
    gape_graph = torch.zeros_like(ape)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bwd.execute(kv2, score2, ape, cu, cuc, go2, grad_kv, grad_score, gape_graph)
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.allclose(gape_graph, 2 * ref, rtol=0, atol=2e-3)

    # The wrapper path does NOT accumulate: fresh zeroed buffer per call.
    g1 = compressor.csa_compressor_backward_wrapper(kv2, score2, ape, cu, cuc, go2, ratio=ratio, head_dim=d, coff=coff)
    g2 = compressor.csa_compressor_backward_wrapper(kv2, score2, ape, cu, cuc, go2, ratio=ratio, head_dim=d, coff=coff)
    torch.cuda.synchronize()
    assert torch.allclose(g1["grad_ape"], ref, rtol=0, atol=1e-3)
    assert torch.allclose(g2["grad_ape"], ref, rtol=0, atol=1e-3)


# ---------------------------------------------------------------------------
# Runtime hazards: alignment, explicit streams, multi-device
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_misaligned_base_pointer_rejected():
    """Contiguous storage-offset views with unaligned base pointers raise ValueError."""
    _require_csa_device()
    compressor = _import_compressor()
    d, ratio, coff = 128, 4, 2
    w = coff * d
    total = 512
    buf = torch.randn(total * w + 8, device="cuda").to(torch.bfloat16)
    kv = buf[2 : 2 + total * w].view(total, w)  # contiguous, 4-byte-aligned base
    assert kv.is_contiguous() and kv.data_ptr() % 16 != 0
    score = torch.randn(total, w, device="cuda").to(torch.bfloat16)
    ape = torch.randn(ratio, w, device="cuda")
    cu = torch.tensor([0, total], dtype=torch.int32, device="cuda")
    cuc = torch.tensor([0, total // ratio], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="aligned"):
        compressor.csa_compressor_forward_wrapper(kv, score, ape, cu, cuc, ratio=ratio, head_dim=d, coff=coff, total_comp=total // ratio)


@pytest.mark.L0
def test_explicit_stream_input_lifetime():
    """Inputs released right after an explicit-stream call are not recycled early.

    The launch path takes raw pointers, so the wrapper must ``record_stream`` its
    operands on the external stream; otherwise the caching allocator can hand the freed
    input storage to allocations on another stream while the kernel is still pending.
    """
    _require_csa_device()
    compressor = _import_compressor()
    if not hasattr(torch.cuda, "_sleep"):
        pytest.skip("torch.cuda._sleep not available")
    import cuda.bindings.driver as cuda_driver

    d, ratio, coff = 128, 4, 2
    w = coff * d
    lens = [4096]
    kv, score, ape, cu, cuc, total_comp, _ = _make_inputs(lens, d, ratio, coff)
    total = kv.shape[0]
    kv2, score2 = kv.view(total, w).contiguous(), score.view(total, w).contiguous()

    # Ground truth on the default stream (from private clones).
    expected = compressor.csa_compressor_forward_wrapper(
        kv2.clone(), score2.clone(), ape.clone(), cu.clone(), cuc.clone(), ratio=ratio, head_dim=d, coff=coff, total_comp=total_comp
    )["out"]
    torch.cuda.synchronize()

    side = torch.cuda.Stream()
    ext = cuda_driver.CUstream(side.cuda_stream)
    with torch.cuda.stream(side):
        torch.cuda._sleep(int(5e8))  # block the side stream so the kernel stays pending
    out = compressor.csa_compressor_forward_wrapper(kv2, score2, ape, cu, cuc, ratio=ratio, head_dim=d, coff=coff, total_comp=total_comp, stream=ext)["out"]
    # Drop every caller reference while the kernel is still queued behind the sleep,
    # then try hard to get the freed storages reallocated and scribbled on the default
    # (idle) stream.
    del kv, score, kv2, score2, ape, cu, cuc
    junk = [torch.full((total, w), 7.0, device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    junk.append(torch.full((ratio, w), 7.0, device="cuda", dtype=torch.float32))
    junk.append(torch.full((64,), 7, device="cuda", dtype=torch.int32))
    torch.cuda.synchronize()
    assert torch.equal(out, expected), "explicit-stream inputs were recycled before the kernel consumed them"


@pytest.mark.L0
def test_multi_device_launch():
    """Tensors on a non-current device produce correct results (device anchoring)."""
    _require_csa_device()
    compressor = _import_compressor()
    if torch.cuda.device_count() < 2:
        pytest.skip("needs >= 2 visible GPUs")
    second_capability = tuple(torch.cuda.get_device_capability(1))
    if second_capability != (9, 0) and second_capability[0] < 10:
        pytest.skip("second GPU is outside the SM90/SM100+ envelope")
    d, ratio, coff = 128, 4, 2
    kv, score, ape, cu, cuc, total_comp, go = _make_inputs([1024], d, ratio, coff, device="cuda:1")
    total = kv.shape[0]
    kv2, score2, go2 = kv.view(total, -1), score.view(total, -1), go.view(total_comp, d)

    assert torch.cuda.current_device() == 0  # launch with a FOREIGN current device
    out_foreign = compressor.csa_compressor_forward_wrapper(kv2, score2, ape, cu, cuc, ratio=ratio, head_dim=d, coff=coff, total_comp=total_comp)["out"]
    grads_foreign = compressor.csa_compressor_backward_wrapper(kv2, score2, ape, cu, cuc, go2, ratio=ratio, head_dim=d, coff=coff)
    torch.cuda.synchronize(torch.device("cuda", 1))

    with torch.cuda.device(1):
        out_native = compressor.csa_compressor_forward_wrapper(kv2, score2, ape, cu, cuc, ratio=ratio, head_dim=d, coff=coff, total_comp=total_comp)["out"]
        grads_native = compressor.csa_compressor_backward_wrapper(kv2, score2, ape, cu, cuc, go2, ratio=ratio, head_dim=d, coff=coff)
        torch.cuda.synchronize()

    assert out_foreign.device == torch.device("cuda", 1)
    assert out_foreign.abs().sum().item() > 0  # the historic failure mode was all-zeros
    assert torch.equal(out_foreign, out_native)
    assert torch.equal(grads_foreign["grad_kv"], grads_native["grad_kv"])
    assert torch.equal(grads_foreign["grad_score"], grads_native["grad_score"])


# ---------------------------------------------------------------------------
# Dynamic packed segment counts
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("ratio,coff", [(2, 2), (4, 2), (128, 1)])
@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "deterministic"])
def test_packed_segment_count_reuses_one_plan(monkeypatch, ratio, coff, deterministic):
    """One compiled plan and one wrapper cache entry pair serve every packed segment count."""
    _require_csa_device(ratio)
    total, d = 1024, 128
    capacity = total // ratio
    _skip_if_bwd_smem_exceeds(ratio, d, coff, capacity)
    compressor = _import_compressor()
    from cudnn.csa.compressor import api as csa_api

    samples = _meta_samples(total=total, d=d, ratio=ratio, coff=coff, n_seg=2, total_comp=capacity)
    fwd = compressor.CSACompressorForward(**samples, ratio=ratio, coff=coff)
    bwd = compressor.CSACompressorBackward(**samples, ratio=ratio, coff=coff, deterministic=deterministic)
    assert fwd.check_support()
    assert bwd.check_support()
    fwd.compile()
    bwd.compile()
    workspace = torch.empty(bwd.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda") if deterministic else None

    tail_seg = total - (6 * ratio + ratio // 2 + 1)
    layouts = [
        [total],
        [513, 257, 254],
        [ratio - 1, 2 * ratio + 1, 1, 3 * ratio, ratio // 2, tail_seg],
        [512, 512, 0, 0, 0, 0, 0, 0],
    ]
    monkeypatch.setattr(csa_api, "_api_cache", csa_api._LruDict())

    for lens in layouts:
        assert sum(lens) == total
        kv, score, ape, cu, cuc, total_true, _ = _make_inputs(lens, d, ratio, coff, seed=100 + len(lens))
        kv2, score2 = kv.view(total, -1), score.view(total, -1)
        gen = torch.Generator(device="cpu").manual_seed(200 + len(lens))
        go = torch.randn(capacity, d, generator=gen, dtype=torch.float32).to(torch.bfloat16).cuda()
        go_zero_pad = go.clone()
        go_zero_pad[total_true:] = 0

        out_shared = torch.full((capacity, d), float("nan"), dtype=torch.bfloat16, device="cuda")
        gkv_shared = torch.full_like(kv2, float("nan"))
        gs_shared = torch.full_like(score2, float("nan"))
        gape_shared = torch.full_like(ape, float("nan")) if deterministic else torch.zeros_like(ape)

        sync_debug_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            fwd.execute(kv2, score2, ape, cu, cuc, out_shared)
            bwd.execute(kv2, score2, ape, cu, cuc, go, gkv_shared, gs_shared, gape_shared, workspace=workspace)
        finally:
            torch.cuda.set_sync_debug_mode(sync_debug_mode)

        exact_samples = _meta_samples(total=total, d=d, ratio=ratio, coff=coff, n_seg=len(lens), total_comp=capacity)
        fwd_exact = compressor.CSACompressorForward(**exact_samples, ratio=ratio, coff=coff)
        bwd_exact = compressor.CSACompressorBackward(**exact_samples, ratio=ratio, coff=coff, deterministic=deterministic)
        assert fwd_exact.check_support()
        assert bwd_exact.check_support()
        fwd_exact.compile()
        bwd_exact.compile()
        out_exact = torch.full((capacity, d), float("nan"), dtype=torch.bfloat16, device="cuda")
        gkv_exact = torch.full_like(kv2, float("nan"))
        gs_exact = torch.full_like(score2, float("nan"))
        gape_exact = torch.full_like(ape, float("nan")) if deterministic else torch.zeros_like(ape)
        workspace_exact = torch.empty(bwd_exact.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda") if deterministic else None
        fwd_exact.execute(kv2, score2, ape, cu, cuc, out_exact)
        bwd_exact.execute(kv2, score2, ape, cu, cuc, go, gkv_exact, gs_exact, gape_exact, workspace=workspace_exact)
        torch.cuda.synchronize()

        assert torch.equal(out_shared, out_exact)
        assert torch.equal(gkv_shared, gkv_exact)
        assert torch.equal(gs_shared, gs_exact)
        if deterministic:
            assert torch.equal(gape_shared, gape_exact)
        else:
            assert torch.allclose(gape_shared, gape_exact, rtol=0, atol=1e-3)

        r_fp32 = _run_eager(kv, score, ape, cu, cuc, capacity, ratio, d, coff, go_zero_pad.view(capacity, 1, d), mode="fp32")
        out_ref, gkv_ref, gs_ref = r_fp32[0].view(capacity, d), r_fp32[1].view_as(kv2), r_fp32[2].view_as(score2)
        assert torch.count_nonzero(out_shared[total_true:]).item() == 0
        if total_true:
            out_diff = (out_shared[:total_true] != out_ref[:total_true]).sum().item()
            assert out_diff <= max(1, int(0.001 * out_shared[:total_true].numel()))
            assert (out_shared[:total_true].float() - out_ref[:total_true].float()).abs().max().item() <= 1.6e-2
        if ratio == 128:
            gkv_diff = (gkv_shared != gkv_ref).sum().item()
            gs_diff = (gs_shared != gs_ref).sum().item()
            assert gkv_diff <= max(1, int(0.001 * gkv_shared.numel()))
            assert gs_diff <= max(1, int(0.001 * gs_shared.numel()))
            assert (gkv_shared.float() - gkv_ref.float()).abs().max().item() <= 1.6e-2
            assert (gs_shared.float() - gs_ref.float()).abs().max().item() <= 1.6e-2
        else:
            assert torch.equal(gkv_shared, gkv_ref)
            assert torch.equal(gs_shared, gs_ref)

        w_out = compressor.csa_compressor_forward_wrapper(kv2, score2, ape, cu, cuc, ratio=ratio, head_dim=d, coff=coff, total_comp=capacity)["out"]
        w_grads = compressor.csa_compressor_backward_wrapper(kv2, score2, ape, cu, cuc, go, ratio=ratio, head_dim=d, coff=coff, deterministic=deterministic)
        torch.cuda.synchronize()
        assert torch.equal(w_out, out_shared)
        if deterministic:
            assert torch.equal(w_grads["grad_ape"], gape_shared)

    assert len(csa_api._api_cache._data) == 2


@pytest.mark.L0
def test_execute_rejects_malformed_runtime_cu_seqlens():
    """Dynamic segment counts still reject malformed, unpaired, mistyped, non-contiguous, or non-CUDA offset tables."""
    _require_csa_device()
    compressor = _import_compressor()
    total, d, ratio, coff = 64, 128, 4, 2
    capacity = total // ratio
    kv, score, ape, cu, cuc, _, go = _make_inputs([32, 32], d, ratio, coff, seed=7)
    kv2, score2, go2 = kv.view(total, -1), score.view(total, -1), go.view(capacity, d)

    samples = _meta_samples(total=total, d=d, ratio=ratio, coff=coff, n_seg=2, total_comp=capacity)
    fwd = compressor.CSACompressorForward(**samples, ratio=ratio, coff=coff)
    bwd = compressor.CSACompressorBackward(**samples, ratio=ratio, coff=coff)
    assert fwd.check_support()
    assert bwd.check_support()
    fwd.compile()
    bwd.compile()

    out = torch.empty((capacity, d), dtype=torch.bfloat16, device="cuda")
    gkv = torch.empty_like(kv2)
    gs = torch.empty_like(score2)
    gape = torch.zeros_like(ape)

    compressor.csa_compressor_forward_wrapper(kv2, score2, ape, cu, cuc, ratio=ratio, head_dim=d, coff=coff, total_comp=capacity)
    compressor.csa_compressor_backward_wrapper(kv2, score2, ape, cu, cuc, go2, ratio=ratio, head_dim=d, coff=coff)

    noncontig_cu = torch.tensor([0, 0, 16, 0, 32, 0, 64, 0], dtype=torch.int32, device="cuda")[::2]
    noncontig_cuc = torch.tensor([0, 0, 4, 0, 8, 0, 16, 0], dtype=torch.int32, device="cuda")[::2]
    assert not noncontig_cu.is_contiguous()

    bad_cases = [
        (torch.tensor([0, 32, 64], dtype=torch.int32, device="cuda"), torch.tensor([0, 4, 8, 16], dtype=torch.int32, device="cuda"), "B \\+ 1 >= 2"),
        (torch.tensor([0], dtype=torch.int32, device="cuda"), torch.tensor([0], dtype=torch.int32, device="cuda"), "B \\+ 1 >= 2"),
        (torch.zeros((2, 2), dtype=torch.int32, device="cuda"), torch.zeros((2, 2), dtype=torch.int32, device="cuda"), "1-D"),
        (torch.tensor([0, 16, 32, 64], dtype=torch.int64, device="cuda"), torch.tensor([0, 4, 8, 16], dtype=torch.int64, device="cuda"), "dtype"),
        (noncontig_cu, noncontig_cuc, "contiguous"),
        (torch.tensor([0, 16, 32, 64], dtype=torch.int32, device="cpu"), torch.tensor([0, 4, 8, 16], dtype=torch.int32, device="cpu"), "CUDA"),
    ]
    for bad_cu, bad_cuc, match in bad_cases:
        with pytest.raises(ValueError, match=match):
            fwd.execute(kv2, score2, ape, bad_cu, bad_cuc, out)
        with pytest.raises(ValueError, match=match):
            bwd.execute(kv2, score2, ape, bad_cu, bad_cuc, go2, gkv, gs, gape)
        with pytest.raises(ValueError, match=match):
            compressor.csa_compressor_forward_wrapper(kv2, score2, ape, bad_cu, bad_cuc, ratio=ratio, head_dim=d, coff=coff, total_comp=capacity)
        with pytest.raises(ValueError, match=match):
            compressor.csa_compressor_backward_wrapper(kv2, score2, ape, bad_cu, bad_cuc, go2, ratio=ratio, head_dim=d, coff=coff)
