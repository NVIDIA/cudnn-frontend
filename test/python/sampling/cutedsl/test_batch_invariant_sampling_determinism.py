# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Determinism, batch-invariance, golden, CUDA-graph capture and FlashInfer bitwise-parity tests for
``cudnn.ops.sampling.softmax_forward``, ``log_softmax_forward`` and ``log_probs_forward`` with
``batch_invariant=True`` (class ``lse.row``).

Forward-only operators: there is no backward API. Every byte of every output is compared: the probabilities (in the input
dtype, and in fp32 with ``out_dtype=torch.float32``), the fp32 log-softmax row and its 16-bit member (``out_dtype`` the
16-bit input dtype), the token log-probabilities (one id and ``K`` ids per row) and the per-row log-sum-exp. The batch
axis is the row axis of the logits; a row's temperature and token ids move with it. Inputs are drawn on the CPU. The exact
CPU model of the class (``sampling_reference.py``) is the independent numerical reference. The shared-memory stage
hand-back (Rule 11) warm-stress cases live in ``test_batch_invariant_sampling_kernel_rules.py``.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest
import torch

import cudnn
import sampling_reference as R
from cudnn.sampling.batch_invariant import classes
from cudnn.sampling.batch_invariant import schedule as C
from determinism_utils import assert_bitwise, assert_golden, assert_replays
from test_batch_invariant_sampling import ids_for, logits, randint, uniform

DTYPES = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}
#: The vocabularies of the FlashInfer parity matrix: one block, an odd short row, a partial block, an odd row one element
#: past a block bucket, a long row, the trainer vocabularies (aligned and odd) and a row one block past a power of two.
PARITY_NS = [64, 300, 1000, 4097, 32000, 151936, 152064, 262208]
#: The masked logits' sentinel: a ``-inf`` logit has probability ``+0`` and log-probability ``-inf``.
NEG_INF = {"log_softmax": -torch.inf, "log_softmax_16": -torch.inf, "token_log_probs": -torch.inf, "token_log_probs_k": -torch.inf}


def outputs(x, temp, ids, ids_k, **kw):
    """Every output of the three ops for one batch, by name (one launch each)."""
    out = {
        "probs": cudnn.ops.sampling.softmax_forward(x, temp, batch_invariant=True, **kw)["probs"],
        "log_softmax": cudnn.ops.sampling.log_softmax_forward(x, temp, batch_invariant=True, **kw)["log_probs"],
    }
    if x.dtype != torch.float32:
        out["probs_f32"] = cudnn.ops.sampling.softmax_forward(x, temp, batch_invariant=True, out_dtype=torch.float32, **kw)["probs"]
        out["log_softmax_16"] = cudnn.ops.sampling.log_softmax_forward(x, temp, batch_invariant=True, out_dtype=x.dtype, **kw)["log_probs"]
    res = cudnn.ops.sampling.log_probs_forward(x, ids, temp, batch_invariant=True, return_lse=True, **kw)
    out["token_log_probs"], out["lse"] = res["log_probs"], res["lse"]
    out["token_log_probs_k"] = cudnn.ops.sampling.log_probs_forward(x, ids_k, temp, batch_invariant=True, **kw)["log_probs"]
    return out


def rows_of(out, idx):
    """The rows ``idx`` of every output (the per-row outputs are indexed along the batch axis)."""
    return {k: v[idx] for k, v in out.items()}


def sm_count(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _case_id(case):
    dtype, N, M, temp = case
    return f"fprop-{dtype}-M{M}xN{N}-{temp}"


def _temperature(form, M, dtype, seed):
    if form == "none":
        return None
    if form == "scalar":
        return 0.37
    if form == "row_f32":
        return uniform(M, 0.25, 1.75, seed)
    return uniform(M, 0.25, 1.75, seed, dtype=dtype)  # "row_in": a per-row tensor of the input dtype (converted to fp32)


#: (dtype, N, M, temperature form): the dispatcher's single-CTA, register-cluster (2 to 16 CTAs) and re-reading-cluster
#: (both vector forms) picks, in both regimes; the staged members are covered by the configuration-agreement tests.
REPLAY_CASES = [
    ("bf16", 4097, 37, "row_f32"),
    ("f16", 1000, 64, "scalar"),
    ("f32", 32000, 13, "none"),
    ("bf16", 151936, 5, "row_in"),
    ("f32", 151936, 300, "row_f32"),
]


@pytest.mark.L0
@pytest.mark.parametrize("case", REPLAY_CASES, ids=_case_id)
def test_replays_with_fresh_buffers_under_concurrent_work(sampling_device, case):
    """Eight executions on fixed inputs with fresh output buffers while another stream keeps the GPU busy give the same
    bytes for every output; PDL on and off give them too; the inputs are never written."""
    dname, N, M, form = case
    dtype = DTYPES[dname]
    x = logits(M, N, dtype, seed=N + M)
    temp = _temperature(form, M, dtype, seed=M)
    ids = ids_for(x, seed=2)
    ids_k = randint(N, (M, 3), seed=3)
    before = [t.clone() for t in (x, ids, ids_k) + ((temp,) if isinstance(temp, torch.Tensor) else ())]

    replayed = assert_replays(lambda: outputs(x, temp, ids, ids_k), repeats=8)
    for pdl in (True, False):
        assert_bitwise(outputs(x, temp, ids, ids_k, enable_pdl=pdl), replayed, f"enable_pdl={pdl}")
    after = [x, ids, ids_k] + ([temp] if isinstance(temp, torch.Tensor) else [])
    for b, a in zip(before, after, strict=True):
        assert torch.equal(b.view(torch.uint8), a.view(torch.uint8)), "an input was written"


#: (dtype, N): batch changes across the dispatcher's regimes (the full batch is wider than the GPU, its sub-batches narrower).
BATCH_CASES = [("bf16", 4097), ("f16", 32000), ("f32", 151936), ("bf16", 151643)]


@pytest.mark.L0
@pytest.mark.parametrize("dname,N", BATCH_CASES, ids=[f"fprop-{d}-N{n}" for d, n in BATCH_CASES])
def test_rows_are_independent_of_the_batch(sampling_device, dname, N):
    """A row alone, packed with neighbours, reordered, duplicated and beside changed neighbours (other finite rows, a NaN
    row, a masked row, an infinite logit) has the same bytes in every output. The full batch is wider than the GPU (the
    dispatcher's throughput regime) and the sub-batches are narrower (its latency regime: other configurations)."""
    dtype = DTYPES[dname]
    M = sm_count(sampling_device) + 11
    x = logits(M, N, dtype, seed=N)
    temps = uniform(M, 0.25, 1.75, seed=4)
    ids = ids_for(x, seed=5)
    ids_k = randint(N, (M, 3), seed=6)
    full = outputs(x, temps, ids, ids_k)
    assert full["probs"].shape == (M, N) and full["lse"].shape == (M,) and full["token_log_probs_k"].shape == (M, 3)

    def sub(idx):
        idx_t = torch.tensor(idx, device=x.device)
        return outputs(x[idx_t].contiguous(), temps[idx_t].contiguous(), ids[idx_t].contiguous(), ids_k[idx_t].contiguous())

    for i in (0, M // 2, M - 1):
        assert_bitwise(sub([i]), rows_of(full, slice(i, i + 1)), f"row {i} alone")
    perm = torch.randperm(M, generator=torch.Generator().manual_seed(7)).tolist()
    assert_bitwise(sub(perm), rows_of(full, torch.tensor(perm, device=x.device)), "reordered")
    for idx in ([3, 3, 9, 3], [M - 1, 0, M - 1], list(range(M - 37, M))):
        assert_bitwise(sub(idx), rows_of(full, torch.tensor(idx, device=x.device)), f"rows {idx[:5]}")

    # The neighbours change; rows 1, 2, 5 and the tail do not.
    keep = [1, 2, 5] + list(range(M - 20, M))
    y = logits(M, N, dtype, seed=N + 1)
    y[0] = float("nan")
    y[3] = float("-inf")
    y[4, N // 2] = float("inf")
    y[keep] = x[keep]
    changed = outputs(y, temps, ids, ids_k)
    kept = torch.tensor(keep, device=x.device)
    assert_bitwise(rows_of(changed, kept), rows_of(full, kept), "neighbours changed")
    # The changed rows follow the declared corners: a NaN or masked row, or an infinite logit, gives a NaN row.
    for r in (0, 3, 4):
        assert torch.isnan(changed["probs"][r].float()).all() and torch.isnan(changed["lse"][r]), r

    empty = outputs(x[:0], temps[:0], ids[:0], ids_k[:0])
    assert {k: tuple(v.shape) for k, v in empty.items()} == {k: (0,) + tuple(v.shape[1:]) for k, v in full.items()}


@pytest.mark.L0
@pytest.mark.parametrize("dname", ["bf16", "f16", "f32"])
def test_dispatcher_regimes_and_sm_counts_give_the_same_bytes(sampling_device, dname):
    """The same rows through the dispatcher's picks for the SM counts of the SM100 / SM103 / SM107 parts and through a
    batch on each side of the regime boundary (rows = SM count - 1 and SM count) give the same bytes."""
    from cudnn.sampling.batch_invariant.api import log_probs_batch_invariant, softmax_batch_invariant

    dtype = DTYPES[dname]
    N = 32000
    sm = sm_count(sampling_device)
    x = logits(sm, N, dtype, seed=8)
    temps = uniform(sm, 0.25, 1.75, seed=9)
    ids = ids_for(x, seed=10)
    picks = {C.default_config(N, M, dtype.itemsize, sm, True).describe() for M in (sm - 1, sm)}
    want = {"probs": softmax_batch_invariant(x, temps)}
    want["token_log_probs"], want["lse"] = log_probs_batch_invariant(x, ids, temps, return_lse=True)
    for part in (148, 152, 204, 224):
        got = {"probs": softmax_batch_invariant(x, temps, sm_count=part)}
        got["token_log_probs"], got["lse"] = log_probs_batch_invariant(x, ids, temps, return_lse=True, sm_count=part)
        assert_bitwise(got, want, f"sm_count={part}")
    head = {"probs": softmax_batch_invariant(x[:-1], temps[:-1])}
    head["token_log_probs"], head["lse"] = log_probs_batch_invariant(x[:-1], ids[:-1], temps[:-1], return_lse=True)
    assert_bitwise(head, rows_of(want, slice(0, sm - 1)), f"rows = SM count - 1 (picks {sorted(picks)})")


def _dyadic(M, N, dtype, seed):
    """Logits that are exact in every input dtype (multiples of 1/8 in [-4, 4]), with a masked tail in row 0 and a masked
    element in row 2: a golden independent of any RNG float stream and of the input conversion."""
    g = torch.Generator().manual_seed(seed)
    x = (torch.randint(-32, 33, (M, N), generator=g).float() / 8.0).to(dtype)
    x[0, N - 40 :] = float("-inf")
    x[2, 7] = float("-inf")
    return x.cuda()


@pytest.mark.L0
@pytest.mark.parametrize("form", ["none", "row_f32"], ids=["no-temperature", "per-row-temperature"])
@pytest.mark.parametrize("dname", ["bf16", "f16", "f32"])
def test_golden(sampling_device, dname, form):
    """One small case per input dtype and scale form (``c = LOG2E`` or ``div(LOG2E, T)``), every output: replayed, equal
    to the exact CPU model, and compared with the committed bytes (skips until a baseline for this runtime is recorded)."""
    dtype = DTYPES[dname]
    M, N = 5, 300
    x = _dyadic(M, N, dtype, seed=20261216)
    temp = _temperature(form, M, dtype, seed=41)
    ids = torch.tensor([N - 1, 0, 7, 150, 299], device=x.device)  # row 0's id is masked: log-probability -inf
    ids_k = torch.tensor([[0, N - 1, 5]] * M, device=x.device)
    out = assert_replays(lambda: outputs(x, temp, ids, ids_k), repeats=4, allowed_inf=NEG_INF)

    ref = R.lse_reference(x, temp, ids)
    refs = {"probs": ref["probs"], "log_softmax": ref["logprobs"], "token_log_probs": ref["logp"], "lse": ref["lse"]}
    if dtype != torch.float32:
        refs["log_softmax_16"] = ref["logprobs_cvt"]
        refs["probs_f32"] = R.lse_reference(x.float(), temp, ids)["probs"]
    assert_bitwise({k: out[k].cpu() for k in refs}, refs, "exact CPU model")
    rows = torch.arange(M).unsqueeze(1)
    ref_k = torch.stack([R.lse_reference(x, temp, ids_k[:, j])["logp"] for j in range(3)], dim=1)
    assert_bitwise({"token_log_probs_k": out["token_log_probs_k"].cpu()}, {"token_log_probs_k": ref_k}, "exact CPU model, K ids")
    # The -inf sentinel sits exactly on the masked logits, with a negative sign.
    masked = torch.isneginf(x.float()).cpu()
    assert torch.equal(torch.isneginf(out["log_softmax"].cpu()), masked) and not torch.isposinf(out["log_softmax"]).any()
    assert torch.equal(torch.isneginf(out["token_log_probs"].cpu()), masked[torch.arange(M), ids.cpu()])
    assert torch.equal(torch.isneginf(out["token_log_probs_k"].cpu()), masked[rows, ids_k.cpu()])
    p_masked = out["probs"][masked.to(x.device)]
    assert bool((p_masked == 0).all()) and not torch.signbit(p_masked).any(), "a masked logit's probability is +0"

    inputs = {"logits": x, "token_ids": ids, "token_ids_k": ids_k}
    if isinstance(temp, torch.Tensor):
        inputs["temperature"] = temp
    assert_golden(f"bi_sampling_lse_row_{dname}_{form}", inputs, out, allowed_inf=NEG_INF, baseline_dir=Path(__file__).with_name("goldens"))


GRAPH_OPS = ["softmax", "softmax_f32", "log_softmax", "log_softmax_16", "log_probs_lse", "log_probs_k"]


@pytest.mark.L0
@pytest.mark.parametrize("op", GRAPH_OPS)
def test_cuda_graph_capture_allocates_nothing_and_never_synchronizes(sampling_device, op):
    """With caller-owned outputs (``out=`` / ``lse_out=``), a per-row fp32 temperature and int64 ids, a warm call allocates
    nothing and never synchronizes, eagerly and inside a CUDA-graph capture; the replays write the bytes of the eager
    allocating call for new inputs into the same buffers."""
    dev = sampling_device
    M, N, dtype = 6, 4097, torch.bfloat16
    xs = [logits(M, N, dtype, seed=50 + i) for i in range(4)]
    temps = uniform(M, 0.25, 1.75, seed=60)
    ids = ids_for(xs[0], seed=61)
    ids_k = randint(N, (M, 5), seed=62)
    xin = xs[0].clone()

    def allocating(x):
        if op == "softmax":
            return {"out": cudnn.ops.sampling.softmax_forward(x, temps, batch_invariant=True)["probs"]}
        if op == "softmax_f32":
            return {"out": cudnn.ops.sampling.softmax_forward(x, temps, batch_invariant=True, out_dtype=torch.float32)["probs"]}
        if op == "log_softmax":
            return {"out": cudnn.ops.sampling.log_softmax_forward(x, temps, batch_invariant=True)["log_probs"]}
        if op == "log_softmax_16":
            return {"out": cudnn.ops.sampling.log_softmax_forward(x, temps, batch_invariant=True, out_dtype=dtype)["log_probs"]}
        if op == "log_probs_lse":
            res = cudnn.ops.sampling.log_probs_forward(x, ids, temps, batch_invariant=True, return_lse=True)
            return {"out": res["log_probs"], "lse_out": res["lse"]}
        return {"out": cudnn.ops.sampling.log_probs_forward(x, ids_k, temps, batch_invariant=True)["log_probs"]}

    refs = [allocating(x) for x in xs]
    bufs = {k: torch.empty_like(v) for k, v in refs[0].items()}

    def run():
        if op == "softmax":
            res = cudnn.ops.sampling.softmax_forward(xin, temps, batch_invariant=True, out=bufs["out"])
        elif op == "softmax_f32":
            res = cudnn.ops.sampling.softmax_forward(xin, temps, batch_invariant=True, out_dtype=torch.float32, out=bufs["out"])
        elif op == "log_softmax":
            res = cudnn.ops.sampling.log_softmax_forward(xin, temps, batch_invariant=True, out=bufs["out"])
        elif op == "log_softmax_16":
            res = cudnn.ops.sampling.log_softmax_forward(xin, temps, batch_invariant=True, out_dtype=dtype, out=bufs["out"])
        elif op == "log_probs_lse":
            res = cudnn.ops.sampling.log_probs_forward(xin, ids, temps, batch_invariant=True, return_lse=True, out=bufs["out"], lse_out=bufs["lse_out"])
        else:
            res = cudnn.ops.sampling.log_probs_forward(xin, ids_k, temps, batch_invariant=True, out=bufs["out"])
        assert all(a is b for a, b in zip(res, bufs.values(), strict=True)), "the caller's buffers are returned as given"

    # Warm call outside capture, then a warm call under sync-debug error mode allocates nothing.
    run()
    torch.cuda.synchronize(dev)
    assert_bitwise({k: v.clone() for k, v in bufs.items()}, refs[0], f"{op} warm call into caller buffers")
    alloc_before = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
    prev_sync = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        run()
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync)
    assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == alloc_before, "a warm call allocated"

    cap_stream = torch.cuda.Stream(device=dev)
    graph = torch.cuda.CUDAGraph()
    try:
        cap_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.graph(graph, stream=cap_stream):
            # Measured inside the capture: capture_begin itself allocates generator-state blocks on some torch versions.
            alloc_cap = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
            prev_sync = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                run()
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync)
            assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == alloc_cap, "the captured call allocated"
        torch.cuda.current_stream(dev).wait_stream(cap_stream)
        for i in (1, 2, 3, 0):
            xin.copy_(xs[i])
            for v in bufs.values():
                v.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(dev)
            assert_bitwise({k: v.clone() for k, v in bufs.items()}, refs[i], f"{op} replay of input {i}")
    finally:
        graph.reset()


def _flashinfer():
    """FlashInfer with the batch-invariant sampling class, or a skip (FE CI does not install FlashInfer)."""
    flashinfer = pytest.importorskip("flashinfer")
    sampling = getattr(flashinfer, "sampling", None)
    if sampling is None or "batch_invariant" not in inspect.signature(sampling.softmax).parameters:
        pytest.skip("the installed FlashInfer lacks softmax(batch_invariant=True)")
    fbi = pytest.importorskip("flashinfer.batch_invariant")
    return flashinfer, fbi


def flashinfer_outputs(flashinfer, x, temp, ids, ids_k):
    """FlashInfer's batch-invariant ``softmax`` / ``log_softmax`` / ``log_probs`` under the names of :func:`outputs`."""
    s = flashinfer.sampling
    out = {
        "probs": s.softmax(x, temp, batch_invariant=True),
        "log_softmax": s.log_softmax(x, temp, batch_invariant=True),
    }
    if x.dtype != torch.float32:
        out["probs_f32"] = s.softmax(x, temp, batch_invariant=True, out_dtype=torch.float32)
        out["log_softmax_16"] = s.log_softmax(x, temp, batch_invariant=True, out_dtype=x.dtype)
    out["token_log_probs"], out["lse"] = s.log_probs(x, ids, temp, return_lse=True, batch_invariant=True)
    out["token_log_probs_k"] = s.log_probs(x, ids_k, temp, batch_invariant=True)
    return out


#: A receipt hashes the term DAG of a whole row (linear in N, about a minute at N = 262208 on the host): every member and
#: scale form is compared up to this vocabulary, one receipt per (vocabulary, dtype) beyond it.
FINGERPRINT_EVERY_MEMBER_N_MAX = 32000


def assert_fingerprints_match(fbi, N, dtype):
    """The receipts of the three ops equal FlashInfer's for both scale forms and every ``out_dtype`` member (the
    temperature form of the softmax receipt alone beyond :data:`FINGERPRINT_EVERY_MEMBER_N_MAX`)."""
    if N > FINGERPRINT_EVERY_MEMBER_N_MAX:
        ours = classes.softmax_fingerprint(N=N, dtype=dtype, temperature=True)
        assert ours == fbi.fingerprint("softmax", N=N, dtype=dtype, temperature=True), (N, dtype, ours)
        return
    for t in (False, True):
        pairs = [
            (classes.softmax_fingerprint(N=N, dtype=dtype, temperature=t), fbi.fingerprint("softmax", N=N, dtype=dtype, temperature=t)),
            (
                classes.softmax_fingerprint(N=N, dtype=dtype, temperature=t, out_dtype=torch.float32),
                fbi.fingerprint("softmax", N=N, dtype=dtype, temperature=t, out_dtype=torch.float32),
            ),
            (classes.log_softmax_fingerprint(N=N, dtype=dtype, temperature=t), fbi.fingerprint("log_softmax", N=N, dtype=dtype, temperature=t)),
            (classes.log_probs_fingerprint(N=N, dtype=dtype, temperature=t), fbi.fingerprint("log_probs", N=N, dtype=dtype, temperature=t)),
        ]
        if dtype != torch.float32:
            pairs.append(
                (
                    classes.log_softmax_fingerprint(N=N, dtype=dtype, temperature=t, out_dtype=dtype),
                    fbi.fingerprint("log_softmax", N=N, dtype=dtype, temperature=t, out_dtype=dtype),
                )
            )
        for ours, theirs in pairs:
            assert ours == theirs and ours.startswith("lse-row-"), (N, dtype, t, ours, theirs)


def assert_dispatcher_matches(elem_bytes):
    """The dispatcher picks FlashInfer's configuration (its own rule and the shared one) in both regimes, for both output
    kinds and the SM counts of the SM100 / SM103 / SM107 parts, on vocabularies at and around each rule's bounds."""
    theirs = importlib.import_module("flashinfer.batch_invariant.sampling.schedule")
    for N in PARITY_NS + [8191, 8193, 19011, 49155, 65536, 128256, 151643, 524288]:
        for M in (1, 37, 147, 148, 204, 256, 4096):
            for sm in (148, 152, 204, 224):
                for ro in (True, False):
                    for name in ("default_config", "shared_default_config"):
                        ours = getattr(C, name)(N, M, elem_bytes, sm, ro).describe()
                        assert ours == getattr(theirs, name)(N, M, elem_bytes, sm, ro).describe(), (name, N, M, elem_bytes, sm, ro, ours)


def _assert_parity(flashinfer, dtype, N, M, seed):
    x = logits(M, N, dtype, seed=seed)
    ids = ids_for(x, seed=seed + 1)
    ids_k = randint(N, (M, 3), seed=seed + 2)
    for form in ("none", "scalar", "row_f32", "row_in"):
        temp = _temperature(form, M, dtype, seed=seed + 3)
        ours = outputs(x, temp, ids, ids_k)
        theirs = flashinfer_outputs(flashinfer, x, temp, ids, ids_k)
        assert_bitwise(ours, theirs, f"FlashInfer parity {dtype} M={M} N={N} temperature={form}")


@pytest.mark.L0
@pytest.mark.parametrize("dname", ["bf16", "f16", "f32"])
def test_matches_flashinfer_batch_invariant_bitwise(sampling_device, dname):
    """Every output of the three ops equals FlashInfer's ``softmax`` / ``log_softmax`` / ``log_probs`` with
    ``batch_invariant=True`` byte for byte (odd vocabulary, every temperature form, one, ``K`` and the most ids per row
    the class serves), the receipts are FlashInfer's, and so are the dispatcher's picks."""
    from cudnn.sampling.batch_invariant.api import MAX_IDS_PER_ROW

    flashinfer, fbi = _flashinfer()
    _assert_parity(flashinfer, DTYPES[dname], 4097, 5, seed=70)
    x = logits(5, 4097, DTYPES[dname], seed=71)
    ids_max = randint(4097, (5, MAX_IDS_PER_ROW), seed=72)
    ours = cudnn.ops.sampling.log_probs_forward(x, ids_max, 0.37, batch_invariant=True)["log_probs"]
    assert_bitwise({"token_log_probs_max": ours}, {"token_log_probs_max": flashinfer.sampling.log_probs(x, ids_max, 0.37, batch_invariant=True)}, "K max")
    assert_fingerprints_match(fbi, 4097, DTYPES[dname])
    assert_dispatcher_matches(DTYPES[dname].itemsize)


@pytest.mark.L1
@pytest.mark.parametrize("N", PARITY_NS)
@pytest.mark.parametrize("dname", ["bf16", "f16", "f32"])
def test_matches_flashinfer_batch_invariant_bitwise_matrix(sampling_device, dname, N):
    """The parity matrix: every mode x input dtype x vocabulary x temperature form, in the latency regime (a few rows) and,
    for the long rows, in the throughput regime (more rows than SMs: the re-reading cluster picks)."""
    flashinfer, fbi = _flashinfer()
    dtype = DTYPES[dname]
    _assert_parity(flashinfer, dtype, N, 3, seed=N)
    if N >= 32000:
        _assert_parity(flashinfer, dtype, N, sm_count(sampling_device) + 3, seed=N + 7)
    assert_fingerprints_match(fbi, N, dtype)
