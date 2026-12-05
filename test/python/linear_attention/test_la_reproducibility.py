# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: determinism, stress, the compiled cache in a fresh process, batch invariance and CUDA-graph replay."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from .la_common import (  # noqa: E402
    CHUNK,
    CUTILE_VARIANTS,
    DETERMINISM_REPEATS,
    EXPANDED_LEAVES,
    LEAF_NAMES,
    SEED,
    STATE_TOL,
    STRESS_REPEATS,
    STRESS_SHAPES,
    VARIANTS,
    assert_bitwise,
    assert_rms_close,
    bits,
    frost_la_unavailable,
    gate_mode_case,
    make_case,
    op_args,
    op_tail,
    pinned_op,
    run_fwd,
    set_seed,
    stress_names,
    stress_round,
    thd_tensors,
    waive_unsupported,
)

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


# ---------------------------------------------------------------------------
# Determinism (contract held by FROST; checked on the cuTile fallback too)
#
# cuTile serves the same ops where FROST does not, so the same checks run on
# it. A variant cuTile has no kernel for is waived; a cuTile failure here means
# the fallback is not bitwise repeatable.
# ---------------------------------------------------------------------------

# The determinism tests run on every backend of the ``backend`` fixture (the cuTile and Hopper rows waive where they have
# no plan).


@pytest.mark.parametrize("variant", VARIANTS)
def test_determinism_fwd(backend, variant):
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253])
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05

    def launch():
        o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
        return o, fs

    with waive_unsupported(backend, variant):
        runs = [launch() for _ in range(DETERMINISM_REPEATS)]
    torch.cuda.synchronize()
    for out in runs[0]:
        assert torch.isfinite(out.float()).all(), f"{variant} fwd: non-finite output in run 0"
    for r, outs in enumerate(runs[1:], start=1):
        for i, (a, b) in enumerate(zip(runs[0], outs)):
            assert_bitwise(f"{variant} fwd output {i} run {r}", b, a)


@pytest.mark.parametrize("variant", VARIANTS)
def test_determinism_bwd(backend, variant):
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253])
    args = thd_tensors(case)
    leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
    with waive_unsupported(backend, variant):
        o, fs = pinned_op(backend, variant)(*args, *op_tail(case))
        dO = torch.randn_like(o)

        def launch():
            return torch.autograd.grad([o], leaves, [dO], retain_graph=True)

        runs = [launch() for _ in range(DETERMINISM_REPEATS)]
        torch.cuda.synchronize()
        for out in runs[0]:
            assert torch.isfinite(out.float()).all(), f"{variant} bwd: non-finite output in run 0"
        for r, outs in enumerate(runs[1:], start=1):
            for i, (a, b) in enumerate(zip(runs[0], outs)):
                assert_bitwise(f"{variant} bwd output {i} run {r}", b, a)


@pytest.mark.parametrize("variant", VARIANTS)
def test_determinism_multi_tile_fwd(backend, variant):
    """Multi-tile grid (B*H >> SM count) with an initial state is bitwise
    repeatable."""
    case = make_case(variant, torch.bfloat16, B=8, T=192, H=64)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05

    def launch():
        o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
        return o, fs

    with waive_unsupported(backend, variant):
        runs = [launch() for _ in range(DETERMINISM_REPEATS)]
    torch.cuda.synchronize()
    for out in runs[0]:
        assert torch.isfinite(out.float()).all(), f"{variant} multi-tile fwd: non-finite output in run 0"
    for r, outs in enumerate(runs[1:], start=1):
        for i, (a, b) in enumerate(zip(runs[0], outs)):
            assert_bitwise(f"{variant} multi-tile fwd output {i} run {r}", b, a)


@pytest.mark.parametrize("variant", VARIANTS)
def test_determinism_multi_tile_bwd(backend, variant):
    case = make_case(variant, torch.bfloat16, B=8, T=192, H=64)
    args = thd_tensors(case)
    leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
    with waive_unsupported(backend, variant):
        o, fs = pinned_op(backend, variant)(*args, *op_tail(case))
        dO = torch.randn_like(o)

        def launch():
            return torch.autograd.grad([o], leaves, [dO], retain_graph=True)

        runs = [launch() for _ in range(DETERMINISM_REPEATS)]
        torch.cuda.synchronize()
        for out in runs[0]:
            assert torch.isfinite(out.float()).all(), f"{variant} multi-tile bwd: non-finite output in run 0"
        for r, outs in enumerate(runs[1:], start=1):
            for i, (a, b) in enumerate(zip(runs[0], outs)):
                assert_bitwise(f"{variant} multi-tile bwd output {i} run {r}", b, a)


@pytest.mark.parametrize("mode", ["log", "safe"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_determinism_bwd_all_grads(backend, variant, mode):
    """Every differentiable input's gradient is bitwise repeatable, not only dq and dk.

    The gate, beta, state and (safe-gate mode) a_log / dt_bias gradients reduce across chunks and heads, which is where
    an unordered accumulation would show up."""
    case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253]), mode, params="random")
    state0 = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True)
    args = thd_tensors(case)
    leaves = [tensor.requires_grad_(True) for tensor in args] + [state0]
    names = [*LEAF_NAMES[variant], "initial_state"]
    if mode == "safe":
        leaves += [kw["a_log"].requires_grad_(True), kw["dt_bias"].requires_grad_(True)]
        names += ["a_log", "dt_bias"]
    with waive_unsupported(backend, variant):
        o, fs = pinned_op(backend, variant)(*args, *op_tail(case), initial_state=state0, output_final_state=True, **kw)
        seeds = [torch.randn_like(o), torch.randn_like(fs)]

        def launch():
            return torch.autograd.grad([o, fs], leaves, seeds, retain_graph=True, allow_unused=True)

        runs = [launch() for _ in range(DETERMINISM_REPEATS)]
    torch.cuda.synchronize()
    assert all(grad is not None for grad in runs[0][:3]), f"{variant} {mode}: dq / dk / dv missing"
    for name, want in zip(names, runs[0]):
        assert want is None or torch.isfinite(want.float()).all(), f"{variant} {mode} d{name}: non-finite gradient"
    for r, grads in enumerate(runs[1:], start=1):
        for name, got, want in zip(names, grads, runs[0]):
            if want is None:
                assert got is None, f"{variant} {mode} d{name} run {r}: gradient appeared"
            else:
                assert_bitwise(f"{variant} {mode} d{name} run {r}", got, want)


# ---------------------------------------------------------------------------
# Stress: repeated execution, and several live graphs, in one process
# ---------------------------------------------------------------------------


def assert_stress_stable(backend, variant, shapes):
    """Round robin over ``shapes`` for STRESS_REPEATS rounds; every shape must
    reproduce its first round bitwise."""
    ref = {}
    for rnd in range(STRESS_REPEATS):
        for si, shape in enumerate(shapes):
            got = stress_round(backend, variant, shape)
            if si not in ref:
                ref[si] = [t.detach().clone() for t in got]
                continue
            for name, want, have in zip(stress_names(variant), ref[si], got):
                assert torch.equal(want, have), f"shape {si} round {rnd}: {name} drifted between executions"


@pytest.mark.parametrize("variant", VARIANTS)
def test_replay_stress(backend, variant):
    """Re-execute one cached plan many times in a single process on freshly
    allocated operands each round."""
    with waive_unsupported(backend, variant):
        assert_stress_stable(backend, variant, STRESS_SHAPES[:1])


@pytest.mark.parametrize("variant", VARIANTS)
def test_multi_graph_stress(backend, variant):
    """Several distinct LA graphs live at once, executed round robin; every
    shape reproduces its first round bitwise."""
    with waive_unsupported(backend, variant):
        assert_stress_stable(backend, variant, STRESS_SHAPES)


@pytest.mark.parametrize("backend", ["frost", "cutile"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_determinism_two_streams(backend, variant):
    """Two concurrent instances on separate streams; every repeat matches its
    own single-stream baseline bitwise. The serial baselines also warm the
    cuTile launch-hint cache, so the concurrent repeats never tune."""
    case_a = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253], seed=SEED)
    case_b = make_case(variant, torch.bfloat16, B=2, T=512, seed=SEED + 1)
    launch_a = lambda: run_fwd(backend, case_a, output_final_state=True)  # noqa: E731
    launch_b = lambda: run_fwd(backend, case_b, output_final_state=True)  # noqa: E731
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    # order the side streams behind the input generation (default stream)
    torch.cuda.synchronize()

    with waive_unsupported(backend, variant), torch.cuda.stream(s1):
        base_a = launch_a()
    torch.cuda.synchronize()
    with torch.cuda.stream(s2):
        base_b = launch_b()
    torch.cuda.synchronize()
    for r in range(DETERMINISM_REPEATS):
        with torch.cuda.stream(s1):
            out_a = launch_a()
        with torch.cuda.stream(s2):
            out_b = launch_b()
        torch.cuda.synchronize()
        for label, base, outs in (("A", base_a, out_a), ("B", base_b, out_b)):
            for i, (x, y) in enumerate(zip(base, outs)):
                assert torch.equal(bits(x), bits(y)), f"stream {label} output {i} differs on concurrent run {r}"


@pytest.mark.parametrize("backend", ["frost", "cutile"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_same_graph_two_streams(backend, variant, dtype):
    """Two backwards of one variant on two streams stay bitwise stable under repeated overlap, for every variant
    and both engines that serve it."""
    case_a = make_case(variant, dtype, T=512, seed=SEED)
    case_b = make_case(variant, dtype, T=512, seed=SEED + 1)
    leaves_a = [tensor.requires_grad_(True) for tensor in thd_tensors(case_a)]
    leaves_b = [tensor.requires_grad_(True) for tensor in thd_tensors(case_b)]
    set_seed(SEED + 2)
    dO_a = torch.randn(case_a.T, case_a.HO, case_a.V, device="cuda", dtype=dtype)
    dO_b = torch.randn(case_b.T, case_b.HO, case_b.V, device="cuda", dtype=dtype)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda.synchronize()

    with waive_unsupported(backend, variant):
        # Build the shared forward/backward artifacts serially. CuTe DSL cold
        # initialization is intentionally outside the concurrency assertion.
        with torch.cuda.stream(s1):
            o_a, _ = pinned_op(backend, variant)(*leaves_a, *op_tail(case_a))
        torch.cuda.synchronize()
        with torch.cuda.stream(s2):
            o_b, _ = pinned_op(backend, variant)(*leaves_b, *op_tail(case_b))
        torch.cuda.synchronize()

        def backward(output, leaves, dO):
            """Run one retained backward graph for repeatable overlap checks."""
            return torch.autograd.grad([output], leaves, [dO], retain_graph=True)

        with torch.cuda.stream(s1):
            baseline_a = backward(o_a, leaves_a, dO_a)
        torch.cuda.synchronize()
        with torch.cuda.stream(s2):
            baseline_b = backward(o_b, leaves_b, dO_b)
        torch.cuda.synchronize()

        for repeat in range(4):
            with torch.cuda.stream(s1):
                grads_a = backward(o_a, leaves_a, dO_a)
            with torch.cuda.stream(s2):
                grads_b = backward(o_b, leaves_b, dO_b)
            torch.cuda.synchronize()
            for label, baseline, grads in (("A", baseline_a, grads_a), ("B", baseline_b, grads_b)):
                for name, want, got in zip(LEAF_NAMES[variant], baseline, grads):
                    assert_bitwise(f"stream {label} d{name} repeat {repeat}", got, want)


# ---------------------------------------------------------------------------
# Compiled cache: a training step in a fresh process
# ---------------------------------------------------------------------------

RELOAD_CHILD = r"""
import hashlib, json, sys
from pathlib import Path
import torch, cudnn
from linear_attention.la_common import make_case, op, op_tail, random_state, summary_bwd_inputs, thd_tensors
variant, phase, result_path, expected_module = sys.argv[1:]
assert Path(cudnn.__file__).resolve() == Path(expected_module).resolve(), cudnn.__file__
case = make_case(variant, torch.bfloat16, seq_lens=[128, 64], H=4)
d_o, _, d_final = summary_bwd_inputs(case)
seed = random_state(case).requires_grad_(True)
leaves = [t.requires_grad_(True) for t in thd_tensors(case)]
o, fs = op(variant)(*leaves, *op_tail(case), initial_state=seed, output_final_state=True, plan_name=f"{variant}_frost")
tensors = [o, fs]
if phase != "forward":
    tensors += torch.autograd.grad([o, fs], leaves + [seed], [d_o, d_final])
digests = [hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest() for t in tensors]
Path(result_path).write_text(json.dumps(digests))
"""


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_training_step_reloads_in_a_fresh_process(backend, variant, tmp_path):
    """The backward of a training step stores its compiled hosts in the on-disk cache, and a fresh process runs the same step
    from them: it leaves the cache directory as it found it and returns the same o, final_state and gradients."""
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    cache = tmp_path / "cache"
    env = dict(os.environ, CUDNN_FRONTEND_COMPILED_CACHE=str(cache), CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO="0")
    env.pop("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", None)
    module_path = Path(cudnn.__file__).resolve()
    env["PYTHONPATH"] = os.pathsep.join([str(module_path.parent.parent), str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
    results, listings = [], []
    for phase in ("forward", "cold", "warm"):
        path = tmp_path / f"{phase}.json"
        process = subprocess.run(
            [sys.executable, "-c", RELOAD_CHILD, variant, phase, str(path), str(module_path)],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert process.returncode == 0, process.stdout[-4000:] + process.stderr[-6000:]
        results.append(json.loads(path.read_text()))
        listings.append(sorted((str(p.relative_to(cache)), p.stat().st_size, p.stat().st_mtime_ns) for p in cache.rglob("*") if p.is_file()))
    objects = [{name for name, _, _ in listing if name.endswith("kernel.o")} for listing in listings]
    assert objects[1] > objects[0], "the backward stored no compiled kernel object (kernel.o) in the cache directory"
    assert listings[2] == listings[1], "the warm process rewrote or added cache artifacts instead of reusing them"
    assert results[2] == results[1], "the warm process computed different outputs from the cached artifacts"


# ---------------------------------------------------------------------------
# Batch invariance (whole-sequence work items; packed == solo, bitwise)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_batch_invariance_fwd(backend, variant):
    """Under batch_invariant=True each packed sequence matches its solo B = 1 run bitwise."""
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253])
    o, fs = run_fwd(backend, case, output_final_state=True, batch_invariant=True)
    bounds = case.cu.tolist()
    for n in range(case.N):
        s, e = bounds[n], bounds[n + 1]
        if s == e:
            continue
        with waive_unsupported(backend, variant):
            o_solo, fs_solo = pinned_op(backend, variant)(*op_args(case, window=(s, e)), output_final_state=True, batch_invariant=True)
        assert torch.equal(bits(o[s:e]), bits(o_solo)), f"seq {n}: packed o differs from solo"
        assert torch.equal(bits(fs[n]), bits(fs_solo[0])), f"seq {n}: packed final state differs from solo"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_batch_invariance_bwd(backend, variant):
    """Under batch_invariant=True a sequence's grads match its solo B = 1 run bitwise."""
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253])
    args = thd_tensors(case)
    leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
    s, e = 0, 497
    with waive_unsupported(backend, variant):
        o, fs = pinned_op(backend, variant)(*args, *op_tail(case), batch_invariant=True)
        dO = torch.randn_like(o)
        grads_packed = torch.autograd.grad([o], leaves, [dO], retain_graph=True)
        solo_args = op_args(case, window=(s, e))
        solo_leaves = [solo_args[0].requires_grad_(True), solo_args[1].requires_grad_(True)]
        o_solo, fs_solo = pinned_op(backend, variant)(*solo_args, batch_invariant=True)
        grads_solo = torch.autograd.grad([o_solo], solo_leaves, [dO[s:e].clone()])
    for name, gp, gs in zip(("q", "k"), grads_packed, grads_solo):
        scale = case.n if name in EXPANDED_LEAVES else 1
        rows = slice(s * scale, e * scale)
        assert torch.equal(bits(gp[rows]), bits(gs)), f"packed d{name} slice differs from solo"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_checkpoint_reuse(backend, variant, K):
    """With chunk-cadence checkpoints (the chunk in kernel rows: for a sub-token family that is
    64 expanded rows, not a real-token boundary) the backward consumes the forward's series
    instead of rebuilding it; the grads match the no-checkpoint backward bitwise."""
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253], K=K)
    grads_by_mode = []
    for ckpt in (0, CHUNK[variant]):
        args = thd_tensors(case)
        leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
        with waive_unsupported(backend, variant):
            out = pinned_op(backend, variant)(*args, *op_tail(case), checkpoint_every_n_tokens=ckpt)
            o = out[0]
            set_seed(SEED + 5)
            dO = torch.randn_like(o)
            grads_by_mode.append(torch.autograd.grad([o], leaves, [dO]))
    for gr, gc in zip(grads_by_mode[0], grads_by_mode[1]):
        assert torch.equal(bits(gr), bits(gc)), "checkpoint-reuse grads differ from the no-checkpoint backward"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("rows", ["fp32", "io"])
@pytest.mark.parametrize("K,ckpt_mult", [(128, 2), (128, 3), (64, 2)])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_coarse_checkpoint_seeded(backend, variant, ckpt_mult, K, rows):
    """With a coarse checkpoint cadence the backward rebuilds the dense series from the coarse
    rows: from io-dtype rows (the default) the grads track the no-checkpoint backward from a zero initial state within 2e-3, from
    fp32 rows (``checkpoint_dtype``) they match it bitwise; both arms batch-invariant."""
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253], K=K)
    row_dtype = dict(checkpoint_dtype=torch.float32) if rows == "fp32" else {}
    grads_by_mode = []
    for ckpt in (0, CHUNK[variant] * ckpt_mult):
        args = thd_tensors(case)
        leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
        with waive_unsupported(backend, variant):
            out = pinned_op(backend, variant)(*args, *op_tail(case), checkpoint_every_n_tokens=ckpt * case.n, batch_invariant=True, **row_dtype)
            o = out[0]
            set_seed(SEED + 5)
            dO = torch.randn_like(o)
            grads_by_mode.append(torch.autograd.grad([o], leaves, [dO]))
    for name, gr, gc in zip(("dq", "dk"), grads_by_mode[0], grads_by_mode[1]):
        if rows == "io":
            assert torch.isfinite(gc.float()).all(), f"coarse-checkpoint {name} is not finite"
            assert_rms_close(f"coarse-checkpoint {name}", gc, gr, 2e-3)
        else:
            assert torch.equal(bits(gr), bits(gc)), f"coarse-checkpoint {name} differs from the dense-cadence path"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fp32_checkpoints_at_chunk_cadence(backend, variant, K):
    """``checkpoint_dtype=torch.float32`` stores fp32 rows at the chunk cadence: they round to the io-dtype rows bitwise, and
    the backward, which regenerates the dense series from them instead of reusing them, matches the io-row path bitwise."""
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253], K=K)
    rows, grads_by_mode = [], []
    for dtype in (None, torch.float32):
        args = thd_tensors(case)
        leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
        with waive_unsupported(backend, variant):
            out = pinned_op(backend, variant)(*args, *op_tail(case), checkpoint_every_n_tokens=CHUNK[variant], checkpoint_dtype=dtype)
            rows.append(out[2])
            o = out[0]
            set_seed(SEED + 5)
            dO = torch.randn_like(o)
            grads_by_mode.append(torch.autograd.grad([o], leaves, [dO]))
    assert rows[0].dtype == case.dtype and rows[1].dtype == torch.float32
    # shape[0] is a capacity bound; the valid rows pack first (one per CHUNK kernel rows from each sequence start, end excluded)
    bounds = case.cu.tolist()
    valid = sum((sl * case.n - 1) // CHUNK[variant] + 1 for sl in (b - a for a, b in zip(bounds, bounds[1:])) if sl > 0)
    assert torch.equal(bits(rows[0][:valid]), bits(rows[1][:valid].to(case.dtype))), "fp32 rows do not round to the io-dtype rows"
    for name, gr, gc in zip(("dq", "dk"), grads_by_mode[0], grads_by_mode[1]):
        assert torch.equal(bits(gr), bits(gc)), f"fp32-row {name} differs from the io-row path"


@pytest.mark.parametrize("backend", ["cutile"], indirect=True)
@pytest.mark.parametrize("variant", CUTILE_VARIANTS)
def test_batch_invariance_cutile(backend, variant):
    """cuTile is batch-invariant by construction; the flag must hold there too."""
    case = make_case(variant, torch.bfloat16, seq_lens=[497, 16, 1, 480, 0, 253])
    o, fs = run_fwd(backend, case, output_final_state=True, batch_invariant=True)
    bounds = case.cu.tolist()
    for n in range(case.N):
        s, e = bounds[n], bounds[n + 1]
        if s == e:
            continue
        with waive_unsupported(backend, variant):
            o_solo, fs_solo = pinned_op(backend, variant)(*op_args(case, window=(s, e)), output_final_state=True, batch_invariant=True)
        assert torch.equal(bits(o[s:e]), bits(o_solo)), f"seq {n}: packed o differs from solo"
        assert torch.equal(bits(fs[n]), bits(fs_solo[0])), f"seq {n}: packed final state differs from solo"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_batch_invariance_with_coarse_checkpoints(backend, variant):
    """batch_invariant=True composes with a coarser checkpoint cadence."""
    ckpt = CHUNK[variant] * 2
    T = 4 * ckpt
    case = make_case(variant, torch.bfloat16, T=T)
    o, fs, state_checkpoints = run_fwd(backend, case, output_final_state=True, batch_invariant=True, checkpoint_every_n_tokens=ckpt * case.n)
    assert state_checkpoints.shape == (T // ckpt + 1, case.HO, case.V, case.K)
    assert not state_checkpoints[0].any(), "row 0 must be the (zero) incoming state"
    n = ckpt
    with waive_unsupported(backend, variant):
        _, fs_p = pinned_op(backend, variant)(*op_args(case, window=(0, n)), output_final_state=True)
    assert_rms_close("state_checkpoints[1]", state_checkpoints[1], fs_p[0], STATE_TOL[case.dtype])


@pytest.mark.parametrize("variant", VARIANTS)
def test_execute_from_a_thread_with_no_cuda_context(backend, variant):
    """Forward and backward from a fresh thread with no bound CUDA context match
    the warm-thread run bitwise."""
    from cuda.bindings import driver as drv

    case = make_case(variant, torch.bfloat16, T=256)
    args = thd_tensors(case)
    leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
    seen = {}

    set_seed(SEED + 7)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)

    def run_on_cold_thread():
        seen["before"] = int(drv.cuCtxGetCurrent()[1])
        try:
            # batch_invariant: the op itself is the first launch that binds a context
            o, _ = pinned_op(backend, variant)(*args, *op_tail(case), batch_invariant=True)
            seen["o"] = o.detach().clone()
            seen["grads"] = torch.autograd.grad([o], leaves, [dO])
        except Exception as exc:
            seen["exc"] = exc
        seen["after"] = int(drv.cuCtxGetCurrent()[1])

    worker = threading.Thread(target=run_on_cold_thread)
    with waive_unsupported(backend, variant):
        worker.start()
        worker.join()
        if "exc" in seen:
            raise seen["exc"]
    assert seen["before"] == 0, "the worker thread was already bound, so this no longer covers the cold path"
    assert seen["after"] != 0, "execute left the calling thread with no CUDA context"
    # the cold thread must not just survive, it must compute what the warm one does
    with waive_unsupported(backend, variant):
        o_warm, _ = pinned_op(backend, variant)(*args, *op_tail(case), batch_invariant=True)
        grads_warm = torch.autograd.grad([o_warm], leaves, [dO])
    assert_bitwise("o", seen["o"], o_warm)
    for name, cold, warm in zip(("dQ", "dK"), seen["grads"], grads_warm):
        assert_bitwise(name, cold, warm)


# ---------------------------------------------------------------------------
# CUDA-graph replay (contract held by the FROST backend)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_cuda_graph_replay_fwd(backend, variant):
    case = make_case(variant, torch.bfloat16, B=2, T=256)

    def launch():
        return pinned_op(backend, variant)(*op_args(case), output_final_state=True)

    with waive_unsupported(backend, variant):
        eager = launch()
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(3):
                launch()
        torch.cuda.current_stream().wait_stream(warmup)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = launch()
        graph.replay()
        torch.cuda.synchronize()
    for i, (a, b) in enumerate(zip(eager, captured)):
        assert torch.equal(bits(a), bits(b)), f"replayed output {i} differs from eager"
