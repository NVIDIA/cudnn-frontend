# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: the tests that need the GPU to themselves (``gpu_exclusive``)."""

from __future__ import annotations

import contextlib
import itertools
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from .la_common import (  # noqa: E402
    CUTILE_VARIANTS,
    HOUSEHOLDER_VARIANTS,
    INVARIANT_TOL,
    LEAF_NAMES,
    LONG_BWD_TOL,
    LONG_STATE_GRAD_TOL,
    SEED,
    VARIANTS,
    assert_bitwise,
    assert_long_grads_close,
    assert_rms_close,
    frost_la_unavailable,
    long_case,
    long_grads,
    long_reference_grads,
    make_case,
    op_tail,
    packed_kda_inputs,
    pinned_op,
    prepared_kda_graph,
    random_state,
    set_seed,
    sm_count,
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
# Hang regression (mbarrier parity-aperture class)
# ---------------------------------------------------------------------------

HANG_STRESS_ITERS = int(os.environ.get("CUDNN_LA_HANG_STRESS_ITERS", "400"))
HANG_STRESS_TIMEOUT = float(os.environ.get("CUDNN_LA_HANG_STRESS_TIMEOUT", "120"))
HANG_STRESS_COMPILE_TIMEOUT = float(os.environ.get("CUDNN_LA_HANG_STRESS_COMPILE_TIMEOUT", "900"))


@contextlib.contextmanager
def wedge_watchdog(label, heartbeat, capfd=None, timeout=None):
    timeout = HANG_STRESS_TIMEOUT if timeout is None else timeout
    done = threading.Event()

    def watch():
        while not done.wait(5.0):
            if time.monotonic() - heartbeat[0] > timeout:
                message = f"\nHANG: {label} made no progress for {timeout:.0f}s; " "GPU kernel wedge (mbarrier parity-aperture class); aborting process"
                with contextlib.suppress(Exception):
                    with capfd.disabled() if capfd is not None else contextlib.nullcontext():
                        print(message, flush=True)
                os._exit(70)

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def run_hang_stress(backend, case, *, use_initial_state=False, fwd_each_iter=False, iters=None, label="", capfd=None):
    """Repeated backward over a retained graph of a boundary-dense case under a
    watchdog; the previous grads are NaN-filled and freed before the next
    launch, and the last iteration must be finite and bitwise the first."""
    iters = HANG_STRESS_ITERS if iters is None else iters

    def build_inputs(c):
        leaves = [t.requires_grad_(True) for t in thd_tensors(c)]
        state0 = None
        if use_initial_state:
            state0 = (torch.randn(c.N, c.HO, c.V, c.K, device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True)
        return leaves, state0

    heartbeat = [time.monotonic()]
    with waive_unsupported(backend, case.variant):
        fn = pinned_op(backend, case.variant)
        # compile on a small case first so the real case runs under the tight watchdog
        tiny = make_case(case.variant, case.dtype, T=64, H=16)
        tiny_leaves, tiny_state0 = build_inputs(tiny)
        with wedge_watchdog(f"{label} (compile warmup)", heartbeat, capfd=capfd, timeout=HANG_STRESS_COMPILE_TIMEOUT):
            o, fs = fn(*tiny_leaves, *op_tail(tiny), initial_state=tiny_state0, output_final_state=True)
            torch.autograd.grad([o], tiny_leaves + ([tiny_state0] if use_initial_state else []), [torch.randn_like(o)])
            torch.cuda.synchronize()
        del o, fs, tiny_leaves, tiny_state0
        leaves, state0 = build_inputs(case)
        grad_inputs = leaves + ([state0] if use_initial_state else [])
        heartbeat[0] = time.monotonic()
        with wedge_watchdog(label, heartbeat, capfd=capfd):
            o, fs = fn(*leaves, *op_tail(case), initial_state=state0, output_final_state=True)
            dO = torch.randn_like(o)
            grads = torch.autograd.grad([o], grad_inputs, [dO], retain_graph=True)
            torch.cuda.synchronize()
            want = [g.detach().clone() for g in grads]
            heartbeat[0] = time.monotonic()
            for _ in range(iters):
                for g in grads:
                    g.fill_(float("nan"))
                del grads
                if fwd_each_iter:
                    o, fs = fn(*leaves, *op_tail(case), initial_state=state0, output_final_state=True)
                grads = torch.autograd.grad([o], grad_inputs, [dO], retain_graph=not fwd_each_iter)
                torch.cuda.synchronize()
                heartbeat[0] = time.monotonic()
        assert torch.isfinite(o.float()).all(), "non-finite forward output after stress"
        names = list(LEAF_NAMES[case.variant]) + (["initial_state"] if use_initial_state else [])
        for name, g, w in zip(names, grads, want):
            assert torch.isfinite(g.float()).all(), f"non-finite d{name} after stress"
            assert torch.equal(g, w), f"d{name} drifted across stress iterations (same inputs, same dO)"


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_hang_stress_tile_boundary_pipeline(backend, variant, capfd):
    """Hang stress with many short tiles per CTA."""
    case = make_case(variant, torch.bfloat16, seq_lens=[128] * 148, H=16)
    run_hang_stress(backend, case, label=f"tile_boundary_pipeline[{variant}]", capfd=capfd)


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_hang_stress_zero_length_tiles(backend, variant, capfd):
    """Hang stress with chunked tiles alternating with zero-length work items."""
    case = make_case(variant, torch.bfloat16, seq_lens=[64, 0] * 96, H=16)
    run_hang_stress(backend, case, label=f"zero_length_tiles[{variant}]", capfd=capfd)


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_hang_stress_initial_state_boundaries(backend, variant, capfd):
    """Hang stress with initial-state builds over boundary-dense varlen, forward
    each iteration."""
    case = make_case(variant, torch.bfloat16, seq_lens=[64, 0, 128, 0, 64] * 24, H=16)
    run_hang_stress(backend, case, use_initial_state=True, fwd_each_iter=True, label=f"initial_state_boundaries[{variant}]", capfd=capfd)


# ---------------------------------------------------------------------------
# Concurrent SM occupancy (#1032)
# ---------------------------------------------------------------------------

SM_BLOCKER_SOURCE = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

__global__ void occupy_sms(int* smids, unsigned long long cycles) {
    extern __shared__ volatile unsigned char scratch[];
    scratch[threadIdx.x] = static_cast<unsigned char>(threadIdx.x);
    __syncthreads();
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    if (threadIdx.x == 0) smids[blockIdx.x] = smid;
    unsigned long long start = clock64();
    while (clock64() - start < cycles) {
        asm volatile("nanosleep.u32 1000;");
    }
    scratch[threadIdx.x] = scratch[threadIdx.x];
}

void block_sms(torch::Tensor smids, int64_t cycles) {
    c10::cuda::CUDAGuard guard(smids.device());
    constexpr int shared_bytes = 160 * 1024;
    C10_CUDA_CHECK(cudaFuncSetAttribute(occupy_sms,
        cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    occupy_sms<<<smids.numel(), 32, shared_bytes,
        c10::cuda::getCurrentCUDAStream()>>>(smids.data_ptr<int>(), cycles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

OCCUPANCY_SEQ_LENS = [248] * 31 + [247, 247, 10]


@pytest.fixture(scope="module")
def sm_blocker():
    """A kernel parking one 160 KB-SMEM CTA on each of ``smids.numel()`` SMs for ``cycles``, so a persistent kernel launched
    beside it cannot place one CTA per SM."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires Blackwell FROST kernels")
    if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
        pytest.skip("requires concurrent CUDA streams")
    from torch.utils.cpp_extension import CUDA_HOME, load_inline

    if CUDA_HOME is None:
        pytest.skip("requires nvcc for the occupancy kernel")
    major, minor = torch.cuda.get_device_capability()
    return load_inline(
        name="la_sm_blocker",
        cpp_sources="void block_sms(torch::Tensor smids, int64_t cycles);",
        cuda_sources=SM_BLOCKER_SOURCE,
        functions=["block_sms"],
        extra_cuda_cflags=["-O2", f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"],
    )


def occupancy_case(variant, shape):
    """34 sequences of 248 tokens on 64 heads (2176 backward items, not a multiple of 148 or 152 SMs; GDP at V=64 so its own
    backward kernel runs), or one 32768-token sequence on 8 heads (128 items).  Where a count is a whole multiple of the SM
    count the head count steps up by one."""
    if shape == "1x32768_h8":
        heads = 8 if (16 * 8) % sm_count() else 9
        return long_case(variant, [32768], H=heads, HV=heads)
    heads = 64 if (len(OCCUPANCY_SEQ_LENS) * 64) % sm_count() else 65
    return make_case(variant, torch.bfloat16, seq_lens=OCCUPANCY_SEQ_LENS, H=heads, V=64 if variant in HOUSEHOLDER_VARIANTS else 128)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("shape", ["34x248_h64", "34x248_h64_invariant", "1x32768_h8"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_under_sm_occupancy(backend, variant, shape, sm_blocker):
    """Work counts that do not divide the SM count must not make results depend on which SM runs what (#1032): with 32 SMs
    held by another stream, every gradient is written and bitwise the unblocked run's."""
    case = occupancy_case(variant, shape)
    leaves = dict(zip(LEAF_NAMES[variant], (t.requires_grad_(True) for t in thd_tensors(case))))
    with waive_unsupported(backend, variant):
        o = pinned_op(backend, variant)(*leaves.values(), *op_tail(case), batch_invariant=shape == "34x248_h64_invariant")[0]
    set_seed(SEED + 7)
    dO = torch.randn_like(o) * 0.01
    targets = list(leaves.values())
    reference = tuple(g.detach().clone() for g in torch.autograd.grad(o, targets, dO, retain_graph=True))
    assert all(bool(g.isfinite().all()) for g in reference)

    stream = torch.cuda.Stream()
    smids = torch.empty(32, device="cuda", dtype=torch.int32)
    with torch.cuda.stream(stream):
        sm_blocker.block_sms(smids, 1000)
    torch.cuda.synchronize()
    original_empty, original_empty_like = torch.empty, torch.empty_like

    def poison(allocate):
        def empty(*args, **kwargs):
            tensor = allocate(*args, **kwargs)
            if tensor.is_cuda and tensor.is_floating_point():
                tensor.fill_(float("nan"))
            return tensor

        return empty

    for _ in range(3):
        with torch.cuda.stream(stream):
            sm_blocker.block_sms(smids, 500_000_000)
        time.sleep(0.02)
        try:
            with patch("torch.empty", poison(original_empty)), patch("torch.empty_like", poison(original_empty_like)):
                gradients = torch.autograd.grad(o, targets, dO, retain_graph=True)
        finally:
            torch.cuda.synchronize()
        for name, actual, expected in zip(leaves, gradients, reference):
            assert torch.isfinite(actual).all(), f"unwritten d{name}; occupied SMs: {smids.tolist()}"
            assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)), name


class Picking:
    """A stand-in for ``exhaustive_search`` that forces candidate ``index`` instead of timing the candidates.

    The real tuner compiles and launches every candidate and drops the ones that fail, so a candidate the compiler
    rejects (cuda-tile 1.4.0 on SM100 rejects occupancy 8 for ``recompute_w_u_fwd_kda_kernel``) can never become its
    pick. The stand-in applies the same filter: it launches the forced candidate once and, if that raises, steps down to
    the nearest lower candidate that runs; candidate 0 is the kernel's default and must run. ``forced`` records, per
    kernel, the candidates that were in fact exercised and ``excluded`` the ones the compiler rejected, so a compile
    exclusion is reported apart from a byte mismatch."""

    def __init__(self, index):
        self.index = index
        self.forced = {}
        self.excluded = set()
        self.domain = {}  # kernel name -> number of candidates of its launch

    @property
    def covered(self):
        """Whether every launch seen so far has a candidate at ``index``; False once ``index`` passes every domain."""
        return any(size > self.index for size in self.domain.values())

    def __call__(self, configs, stream, grid_fn, kernel, args_fn, hints_fn):
        from cudnn.linear_attention.cutile.kernels import common

        name = getattr(getattr(kernel, "_pyfunc", None), "__name__", repr(kernel))
        self.domain[name] = len(configs)
        for i in range(min(self.index, len(configs) - 1), -1, -1):
            cfg = configs[i]
            try:
                hints = hints_fn(cfg)  # empty for the BV sweep, whose candidates differ in grid and args only
                common.ct.launch(stream, grid_fn(cfg), kernel.replace_hints(**hints) if hints else kernel, args_fn(cfg))
            except Exception as error:
                assert i > 0, f"{name}: the default candidate {vars(cfg)} does not run: {error!r}"
                self.excluded.add((name, tuple(sorted(vars(cfg).items()))))
                continue
            self.forced.setdefault(name, set()).add(i)
            return SimpleNamespace(best=SimpleNamespace(config=cfg))
        raise AssertionError(f"{name}: no candidate ran")  # unreachable: the default candidate asserts above


class Failing:
    """A stand-in for ``exhaustive_search`` that raises, so every launch takes the tuning-failure fallback."""

    def __call__(self, *args, **kwargs):
        raise RuntimeError("autotune failed on purpose")


@pytest.fixture
def tune_cache():
    """An empty in-process launch-hint cache before and after the test, so every round tunes (or is handed a pick)."""
    from cudnn.linear_attention.cutile.kernels import common

    common.launch_hint_cache.clear()
    yield common.launch_hint_cache.clear
    common.launch_hint_cache.clear()


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["cutile"], indirect=True)
@pytest.mark.parametrize("variant", CUTILE_VARIANTS)
def test_determinism_cutile_autotune_configs(backend, variant, tune_cache):
    """Each autotune candidate repeats itself, and so does the tuning-failure fallback.

    The pick is timing-based, so two runs can settle on different candidates, and candidates need not agree with each
    other (the worker-warp count changes the summation tree of a kernel that reduces with ``ct.sum``). What a pinned
    pick relies on is that every candidate replays its own bytes: force each candidate in turn instead of timing them
    and run it twice. A run whose tuning raises or times out launches the first candidate's hints
    (``autotuned_launch``), so the fallback round must replay too."""
    from cudnn.linear_attention.cutile.kernels import common, kda

    shape = dict(seq_lens=[497, 16, 1, 480, 0, 253])
    forced, excluded = {}, set()

    def run_picking(pick):
        tune_cache()
        with patch.object(common, "exhaustive_search", pick), patch.object(kda, "exhaustive_search", pick):
            outputs = stress_round(backend, variant, shape)
        for name, indices in getattr(pick, "forced", {}).items():
            forced.setdefault(name, set()).update(indices)
        excluded.update(getattr(pick, "excluded", ()))
        return outputs

    def check(label, pick, want):
        for name, a, b in zip(stress_names(variant), run_picking(pick), want):
            assert_bitwise(f"{variant} autotune pick {label} repeat {name}", a, b)

    with waive_unsupported(backend, variant):
        first = run_picking(Picking(0))
    check("0", Picking(0), first)
    # every launch has its own domain (occupancy x worker warps, as its call site sweeps it): walk the indices until
    # the largest domain is exhausted, so every executable candidate of every launch is forced at least once
    index = 1
    while True:
        pick = Picking(index)
        want = run_picking(pick)
        if not pick.covered:
            break
        check(str(index), pick, want)
        index += 1
    check("fallback", Failing(), run_picking(Failing()))
    domain = pick.domain
    assert all(
        len(forced[name]) + sum(k == name for k, _ in excluded) >= size for name, size in domain.items()
    ), f"{variant}: not every candidate ran or was excluded: forced {forced}, excluded {sorted(excluded)}, domain {domain}"
    # the comparison means something only if a candidate other than the default ran somewhere
    assert any(indices - {0} for indices in forced.values()), f"{variant}: no autotune candidate beyond the default ran; excluded {sorted(excluded)}"
    if excluded:
        print(f"{variant}: the compiler rejected {sorted(excluded)}; the tuner never picks them, so they are not compared")


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["cutile"], indirect=True)
@pytest.mark.parametrize("variant", ["kda"])
def test_determinism_cutile_kda_bv_candidates_agree(backend, variant, tune_cache):
    """Every BV candidate of the KDA state kernel writes the same bytes, so its sweep needs no host pin.

    ``kda.autotuned_launch_bv`` times the V-tile width BV of ``chunk_gated_delta_rule_fwd_kernel_h_blockdim64`` outside
    the host hooks, so two processes can settle on different widths. BV only partitions the V axis across CTAs (the K
    axis is always reduced in fixed 64-wide blocks), so unlike the worker-warp count it must not change a single
    summation: force each BV in turn, with every hooked launch held at its first candidate, and compare the bytes
    against BV candidate 0, not only against a repeat of the same width."""
    from cudnn.linear_attention.cutile.kernels import common, kda

    shape = dict(seq_lens=[497, 16, 1, 480, 0, 253])

    def run_bv(index):
        tune_cache()
        pick = Picking(index)
        with patch.object(common, "exhaustive_search", Picking(0)), patch.object(kda, "exhaustive_search", pick):
            return pick, stress_round(backend, variant, shape)

    with waive_unsupported(backend, variant):
        first_pick, first = run_bv(0)
    assert first_pick.domain, f"{variant}: no launch took the BV sweep"
    index, forced = 1, set()
    while True:
        pick, outputs = run_bv(index)
        if not pick.covered:
            break
        for name, a, b in zip(stress_names(variant), first, outputs):
            assert_bitwise(f"{variant} BV candidate {index} against candidate 0: {name}", a, b)
        forced.update(i for indices in pick.forced.values() for i in indices)
        index += 1
    assert forced - {0}, f"{variant}: no BV candidate beyond the default ran; excluded {sorted(pick.excluded)}"
    print(f"{variant}: BV candidates {sorted(forced)} of {first_pick.domain} agree byte for byte")


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["cutile"], indirect=True)
@pytest.mark.parametrize("variant", CUTILE_VARIANTS)
def test_determinism_cutile_autotune_host_hooks(backend, variant, tune_cache):
    """A host pins the pick: ``record_hint`` sees every timed winner, and under ``select_hints`` the search never runs
    and the bytes are the chosen candidate's, so a host that records a table and pins from it replays across runs.

    The hooks receive the kernel and the caller's shape key (no device in it), so a table keyed by kernel name and
    shape matches on every rank."""
    from cudnn.linear_attention.cutile.kernels import common, kda

    shape = dict(seq_lens=[497, 16, 1, 480, 0, 253])

    def run(pick, kda_pick=None, **hooks):
        """``pick`` stands in for the hinted search of ``autotuned_launch``; ``kda_pick`` for KDA's BV-width search
        (``autotuned_launch_bv``), which the hooks do not cover because BV never changes the numerics."""
        tune_cache()
        with patch.multiple(common, exhaustive_search=pick, **hooks), patch.object(kda, "exhaustive_search", kda_pick or pick):
            return stress_round(backend, variant, shape)

    recorded = {}

    def record(kernel, key, config):
        assert all(isinstance(part, (int, str)) for part in key), f"{common.kernel_name(kernel)}: shape key {key!r}"
        recorded[(common.kernel_name(kernel), key)] = vars(config)

    with waive_unsupported(backend, variant):
        run(Picking(0), record_hint=record)
        # the host's own errors reach the caller instead of being taken for a tuning failure
        with pytest.raises(RuntimeError, match="the host could not record"):
            run(Picking(0), record_hint=Mock(side_effect=RuntimeError("the host could not record")))
    assert recorded, f"{variant}: no timed winner was recorded"
    assert all(config == vars(common.launch_hint_configs((1,))[0]) for config in recorded.values()), recorded

    # pin every launch to its second candidate: the search must not run, and the bytes are candidate 1's
    searched = Mock(side_effect=RuntimeError("the timed search ran under a host pick"))
    second = lambda kernel, key, configs: configs[1]  # noqa: E731
    pinned = run(searched, kda_pick=Picking(1), select_hints=second)
    searched.assert_not_called()
    for name, a, b in zip(stress_names(variant), pinned, run(searched, kda_pick=Picking(1), select_hints=second)):
        assert_bitwise(f"{variant} host pick repeat {name}", a, b)
    for name, a, b in zip(stress_names(variant), pinned, run(Picking(1))):
        assert_bitwise(f"{variant} host pick vs forced candidate 1 {name}", a, b)


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_half_sm_bwd_matches_invariant_and_reference(backend, variant):
    """One sequence on half the SMs; o, final_state and every gradient against the ``batch_invariant`` run and the fp64
    reference."""
    case = long_case(variant, [4096], H=sm_count() // 2)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    o, fs, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    o_u, fs_u, grads_u, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_rms_close("o default-vs-invariant", o, o_u.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_u.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_u)
    for name, want in long_reference_grads(case, state0, dO, d_final).items():
        assert_rms_close(f"d{name} vs fp64", grads[name], want, LONG_STATE_GRAD_TOL if name == "initial_state" else LONG_BWD_TOL)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("phase", ["fwd", "bwd", "summary", "summary_bwd"])
@pytest.mark.parametrize(
    "dim,dtype,safe_gate",
    [(64, torch.bfloat16, False), (64, torch.float16, True), (128, torch.bfloat16, True), (128, torch.float16, False)],
    ids=["d64-bf16-log", "d64-fp16-safe", "d128-bf16-safe", "d128-fp16-log"],
)
def test_kda_shared_stage_reuse(phase, dim, dtype, safe_gate):
    """Small Racecheck target: wrap shared-memory rings, cross a tail and retain empty identity slots.

    Run under ``compute-sanitizer --tool racecheck --error-exitcode 99``. The original elected generic-memory
    handoffs report RAW/WAR hazards; every shared-memory reader/writer must publish its own barrier credit."""
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    inputs = packed_kda_inputs([265, 129, 0, 1], dtype, safe_gate, key_dim=dim, value_dim=dim)
    handle = cudnn.create_handle()
    cudnn.set_stream(handle=handle, stream=torch.cuda.current_stream().cuda_stream)
    try:
        execute, result, storage, size = prepared_kda_graph(inputs, phase, safe_gate, handle)
        execute()
        expected = {name: value.clone() for name, value in result.items()}
        assert all(torch.isfinite(value).all() for value in expected.values())
        storage[:size].fill_(0xFF)
        for value in result.values():
            value.fill_(float("nan"))
        execute()
        for name, want in expected.items():
            assert_bitwise(f"second execution output {name}", result[name], want)
        assert (storage[size:] == 0xA5).all(), "workspace overrun"
    finally:
        torch.cuda.synchronize()
        cudnn.destroy_handle(handle)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("phase", ["fwd", "bwd", "summary", "summary_bwd"])
@pytest.mark.parametrize(
    "dtype,safe_gate",
    [(torch.bfloat16, False), (torch.bfloat16, True), (torch.float16, False), (torch.float16, True)],
    ids=["bf16-log", "bf16-safe", "fp16-log", "fp16-safe"],
)
def test_kda_ragged_changed_length_replay(phase, dtype, safe_gate):
    """A captured batch_invariant graph over empty, short and long sequences replays byte-identical to an eager graph after the
    lengths change under the same declared shapes, from a poisoned workspace and without writing past it."""
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    lengths = [0, 1, 15, 16, 17, 8191, 8192, 8193, 17001] + [33] * 257
    inputs = packed_kda_inputs(lengths, dtype, safe_gate)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    handle = cudnn.create_handle()
    cudnn.set_stream(handle=handle, stream=stream.cuda_stream)
    captured = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            eager, expected, eager_storage, eager_size = prepared_kda_graph(inputs, phase, safe_gate, handle)
            replayed, actual, storage, size = prepared_kda_graph(inputs, phase, safe_gate, handle)
            eager()
            replayed()
            for name, want in expected.items():
                assert_bitwise(f"second graph output {name}", actual[name], want)
            with torch.cuda.graph(captured, stream=stream):
                old_debug = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    replayed()
                finally:
                    torch.cuda.set_sync_debug_mode(old_debug)
            for change, new_lengths in zip((0.125, -0.25), ([sum(lengths)] + [0] * (len(lengths) - 1), list(reversed(lengths)))):
                inputs["q"].add_(change)
                inputs["v"].add_(change)
                inputs["dO"].add_(change)
                inputs["cu_seqlens"].copy_(torch.tensor([0, *itertools.accumulate(new_lengths)], device="cuda", dtype=torch.int32))
                eager()
                storage[:size].fill_(0xFF)
                for value in actual.values():
                    value.fill_(float("nan"))
                captured.replay()
                for name, want in expected.items():
                    assert_bitwise(f"changed-length replay output {name}", actual[name], want)
                assert (storage[size:] == 0xA5).all(), "replayed graph workspace overrun"
                assert (eager_storage[eager_size:] == 0xA5).all(), "eager graph workspace overrun"
    finally:
        stream.synchronize()
        captured.reset()
        torch.cuda.current_stream().wait_stream(stream)
        cudnn.destroy_handle(handle)
