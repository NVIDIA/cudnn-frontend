# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Determinism, batch-invariance, key, golden and CUDA-graph capture tests for the batch-invariant draws, all with
``batch_invariant=True``: ``cudnn.ops.sampling.from_probs_forward`` and ``from_logits_forward`` (class
``sample.icdf.v1``); ``top_k_from_probs_forward``, ``top_p_from_probs_forward``,
``min_p_from_probs_forward``, ``top_k_top_p_from_probs_forward`` and
``top_k_top_p_from_logits_forward`` (``sample.icdf.v1+support.row.v1``); and ``log_probs_forward`` with
``top_k`` / ``top_p`` / ``min_p`` (the kept-set log-probability, ``kept_log_probs`` below).

Forward-only operators: there is no backward API. Every byte of every output is compared: the tokens, the validity, the
drawn token's log-probability under the full distribution (``logp``) and under the kept set (``kept_logp``), and the
kept-set log-probability of given token ids. Both orders of the top-k + top-p samplers are outputs of one case (the
``top_k_first`` names plain, the ``joint`` ones with a ``_joint`` suffix). The batch axis is the row axis; a row's key
(``seed``, ``offset``), filter values, temperature and token id move with it, so a row's outputs depend on nothing else:
the classes have no slot term. Inputs are built on the CPU. The exact CPU models (``sampling_draw_reference.py``,
``sampling_support_reference.py``, ``sampling_reference.py``) are the independent numerical reference.

Each op runs at one input dtype and vocabulary (``CASES``): the three dtypes and the three temperature forms (none, a
scalar, a per-row tensor) are spread over the ops, and every vocabulary was chosen so that the dispatcher's picks differ
between a batch wider than the GPU and its narrower sub-batches (single-CTA, cluster and re-read members). The kernels'
shared-memory stage hand-back (Rule 11) warm-stress cases live in the draw kernel-rule suites.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import cudnn
import sampling_draw_reference as DR
import sampling_reference as R
from cudnn.sampling.batch_invariant.support_spec import Filters
from determinism_utils import assert_bitwise, assert_golden, assert_replays
from sampling_draw_common import public_name
from sampling_support_reference import kept_log_probs_reference

DTYPES = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}
#: op -> (input dtype, vocabulary). Single-CTA, cluster and re-read members are among the picks of every case (a batch of
#: SM count + 11 rows and its sub-batches of 1 to 37 rows); ``kept_log_probs`` takes a production vocabulary (clusters of
#: 4, 8 and 16 CTAs).
CASES = {
    "sampling_from_probs": ("f32", 4097),
    "sampling_from_logits": ("bf16", 32000),
    "top_k_sampling_from_probs": ("bf16", 32000),
    "top_p_sampling_from_probs": ("f32", 4097),
    "min_p_sampling_from_probs": ("f16", 32768),
    "top_k_top_p_sampling_from_probs": ("f32", 32768),
    "top_k_top_p_sampling_from_logits": ("f16", 32000),
    "kept_log_probs": ("bf16", 151936),
}
OPS = list(CASES)
DRAWS = [op for op in OPS if op != "kept_log_probs"]
LOGITS_OPS = ("sampling_from_logits", "top_k_top_p_sampling_from_logits", "kept_log_probs")
TRUNCATED_PROBS = ("top_k_sampling_from_probs", "top_p_sampling_from_probs", "min_p_sampling_from_probs", "top_k_top_p_sampling_from_probs")
#: The filter values each sampler takes positionally (``kept_log_probs`` takes all three as keywords).
FILTER_ARGS = {
    "sampling_from_probs": (),
    "sampling_from_logits": (),
    "top_k_sampling_from_probs": ("top_k",),
    "top_p_sampling_from_probs": ("top_p",),
    "min_p_sampling_from_probs": ("min_p",),
    "top_k_top_p_sampling_from_probs": ("top_k", "top_p"),
    "top_k_top_p_sampling_from_logits": ("top_k", "top_p"),
    "kept_log_probs": ("top_k", "top_p", "min_p"),
}
#: The per-row fields of a batch each op reads (each with the batch's leading axis: they move with their row).
FIELDS = {op: ("x",) + FILTER_ARGS[op] + ("seed", "offset") for op in DRAWS}
FIELDS["sampling_from_logits"] += ("temperature",)
FIELDS["kept_log_probs"] = ("x", "token_ids") + FILTER_ARGS["kept_log_probs"]
#: ``(filter_apply_order, output-name suffix)`` of each op's launches.
ORDERS = {op: ((None, ""),) for op in OPS}
ORDERS["top_k_top_p_sampling_from_probs"] = ORDERS["top_k_top_p_sampling_from_logits"] = (("top_k_first", ""), ("joint", "_joint"))
#: The temperature forms: ``sampling_from_logits`` a per-row fp32 tensor (``div.rn(LOG2E, T)`` in the kernel), the top-k +
#: top-p logits sampler this scalar (the scale formed on the host), ``kept_log_probs`` none (``LOG2E``).
SCALAR_T = 0.7
#: A dropped token's kept-set log-probability is ``-inf`` (declared); no other output may be infinite here.
ALLOWED_INF = {"log_probs": -torch.inf}
GOLDENS = Path(__file__).with_name("goldens")


def _case_ids(ops):
    return [f"{op}-fprop-{CASES[op][0]}-N{CASES[op][1]}" for op in ops]


def sm_count(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def batch(op, M, seed, *, golden=False):
    """``M`` rows of ``op``'s case on the device, by field (``FIELDS[op]``): weights (``rand ** 3``, every seventh element
    zero, tied maxima in every fourth row) or logits (``2 * randn``, about 1 % masked to ``-inf``, a three-way tie at the
    top of every third row: a distribution spread over many tokens, so the key decides the token); per-row ``top_k``
    (int32, ``N`` and ``1`` among them), ``top_p`` and ``min_p`` (fp32, ``p = 1`` among them), keys (int64), temperatures
    (fp32) and token ids (the row's maximum in every other row). Every row is valid (a positive weight survives every
    filter). Row 5 keeps a wide set (the key test's contrast). With ``golden`` the values are integer multiples of
    ``1/16`` (weights) or ``1/8`` (logits, with a masked tail): exact in every input dtype and independent of the
    floating-point random streams."""
    dname, N = CASES[op]
    dtype = DTYPES[dname]
    g = torch.Generator().manual_seed(seed)
    if op in LOGITS_OPS:
        if golden:
            x = torch.randint(-32, 33, (M, N), generator=g).float() / 8.0
            x[:, N - 40 :] = float("-inf")
        else:
            x = torch.randn(M, N, generator=g) * 2.0
            x[torch.rand(M, N, generator=g) < 0.01] = float("-inf")
        x[1::3, :3] = x[1::3].max(dim=1, keepdim=True).values + 1.0
    else:
        x = torch.randint(0, 33, (M, N), generator=g).float() / 16.0 if golden else torch.rand(M, N, generator=g) ** 3
        x[:, ::7] = 0.0
        top = x[0::4].max(dim=1).values * 1.5
        x[0::4, 1] = top
        x[0::4, 2] = top
    k = torch.randint(1, max(2, N // 2), (M,), generator=g)
    k[2::9] = N
    k[4::9] = 1
    p = torch.rand(M, generator=g) * 0.9 + 0.05
    p[3::9] = 1.0
    mp = torch.rand(M, generator=g) * 0.2
    ids = torch.randint(0, N, (M,), generator=g)
    ids[0::2] = x[0::2].argmax(dim=1)
    if golden and op in LOGITS_OPS and M > 1:
        ids[1] = N - 1  # a masked logit: weight +0, dropped by every filter, so its kept-set log-probability is -inf
    if M > 5:
        k[5], p[5], mp[5] = N // 2, 0.95, 0.0
    fields = {
        "x": x.to(dtype),
        "top_k": k.to(torch.int32),
        "top_p": p,
        "min_p": mp,
        "seed": torch.randint(-(2**62), 2**62, (M,), generator=g),
        "offset": torch.randint(0, 2**40, (M,), generator=g),
        "temperature": torch.rand(M, generator=g) + 0.5,
        "token_ids": ids,
    }
    return {name: fields[name].cuda() for name in FIELDS[op]}


def take(b, idx):
    """The rows ``idx`` of every field of the batch ``b`` (a new batch: its own storage)."""
    sel = torch.tensor(idx, dtype=torch.long)
    return {name: v[sel.to(v.device)].contiguous() for name, v in b.items()}


def rows_of(out, idx):
    """The rows ``idx`` of every output (each output is indexed along the batch axis)."""
    sel = torch.tensor(idx, dtype=torch.long)
    return {name: v[sel.to(v.device)] for name, v in out.items()}


def _call(op, b, order=None, keys=None, **kw):
    """One launch of ``op`` on the batch ``b`` (its ``TupleDict``); ``keys`` replaces the batch's explicit per-row keys."""
    if op == "kept_log_probs":
        return cudnn.ops.sampling.log_probs_forward(
            b["x"], b["token_ids"], None, batch_invariant=True, top_k=b["top_k"], top_p=b["top_p"], min_p=b["min_p"], **kw
        )
    keys = dict(seed=b["seed"], offset=b["offset"]) if keys is None else keys
    if order is not None:
        kw["filter_apply_order"] = order
    if op == "sampling_from_logits":
        kw["temperature"] = b["temperature"]
    elif op == "top_k_top_p_sampling_from_logits":
        kw["temperature"] = SCALAR_T
    fn = getattr(cudnn.ops.sampling, public_name(op))
    return fn(b["x"], *(b[name] for name in FILTER_ARGS[op]), batch_invariant=True, **keys, **kw)


def outputs(op, b, keys=None, **kw):
    """Every output of ``op`` on the batch ``b``, by name: ``samples`` and ``valid`` (the probability samplers), ``samples``
    and ``logp`` (``sampling_from_logits``), ``samples``, ``logp`` and ``kept_logp`` (the top-k + top-p logits sampler), the
    ``joint`` order's under ``*_joint`` names, ``log_probs`` (``kept_log_probs``)."""
    if op == "kept_log_probs":
        return {"log_probs": _call(op, b, **kw)["log_probs"]}
    if op == "sampling_from_logits":
        flags = dict(return_logprob=True)
    elif op == "top_k_top_p_sampling_from_logits":
        flags = dict(return_logprob=True, return_kept_logprob=True)
    else:
        flags = dict(return_valid=True)
    out = {}
    for order, suffix in ORDERS[op]:
        res = _call(op, b, order, keys, **flags, **kw)
        out.update({f"{name}{suffix}": res[name] for name in res.keys()})
    return out


def outputs_into(op, b, bufs):
    """:func:`outputs` without ``valid`` (a requested validity is a comparison the call allocates), written into the
    caller-owned buffers ``bufs`` (``out=``, ``logprob_out=``, ``kept_logprob_out=``), which every call returns as given."""
    if op == "kept_log_probs":
        res = _call(op, b, out=bufs["log_probs"])
        assert res["log_probs"] is bufs["log_probs"], "the caller's buffer is returned as given"
        return
    for order, suffix in ORDERS[op]:
        kw = {"out": bufs[f"samples{suffix}"]}
        if f"logp{suffix}" in bufs:
            kw["logprob_out"] = bufs[f"logp{suffix}"]
        if f"kept_logp{suffix}" in bufs:
            kw["kept_logprob_out"] = bufs[f"kept_logp{suffix}"]
        res = _call(op, b, order, **kw)
        assert all(res[name] is bufs[f"{name}{suffix}"] for name in res.keys()), "the caller's buffers are returned as given"


def _filters(op, b, order):
    """The per-row :class:`Filters` of ``op`` on the batch ``b`` (the exact models' form of the filter values)."""
    vals = {name: b[name].tolist() for name in FILTER_ARGS[op]}
    return [
        Filters(
            top_k=int(vals["top_k"][i]) if "top_k" in vals else None,
            top_p=float(vals["top_p"][i]) if "top_p" in vals else None,
            min_p=float(vals["min_p"][i]) if "min_p" in vals else None,
            order=order or "top_k_first",
        )
        for i in range(b["x"].shape[0])
    ]


def reference(op, b):
    """The exact CPU models' value of every output of :func:`outputs` (on the CPU)."""
    x = b["x"].cpu()
    if op == "kept_log_probs":
        return {"log_probs": kept_log_probs_reference(x, b["token_ids"].tolist(), _filters(op, b, None))}
    seeds, offs = b["seed"].tolist(), b["offset"].tolist()
    if op == "sampling_from_probs":
        r = DR.draw_reference(x, seeds, offs)
        return {"samples": r["samples"].to(torch.int32), "valid": r["valid"]}
    if op == "sampling_from_logits":
        r = DR.draw_reference(x, seeds, offs, from_logits=True, temperature=b["temperature"])
        # R4: the drawn token's log-probability is the row class's at the token
        logp = R.lse_reference(x, b["temperature"], r["samples"])["logp"]
        return {"samples": r["samples"].to(torch.int32), "logp": logp}
    ref = {}
    for order, suffix in ORDERS[op]:
        if op in LOGITS_OPS:
            r = DR.draw_support_reference(x, seeds, offs, _filters(op, b, order), from_logits=True, temperature=SCALAR_T)
            ref[f"samples{suffix}"] = r["samples"].to(torch.int32)
            ref[f"logp{suffix}"] = r["logprobs"]
            ref[f"kept_logp{suffix}"] = r["kept_logprobs"]
        else:
            r = DR.draw_support_reference(x, seeds, offs, _filters(op, b, order))
            ref[f"samples{suffix}"] = r["samples"].to(torch.int32)
            ref[f"valid{suffix}"] = r["valid"]
    return ref


def make_degenerate(op, b):
    """Rows 0, 3 and 4 of the batch ``b`` made outside the classes' domain -- a NaN, an all-zero (weights) or fully masked
    (logits) row, an infinite weight or logit -- and, for the truncated probability samplers, row 6 with a negative
    weight; returns those rows."""
    x = b["x"]
    x[0, 5] = float("nan")
    x[3] = float("-inf") if op in LOGITS_OPS else 0.0
    x[4, 7] = float("inf")
    rows = [0, 3, 4]
    if op in TRUNCATED_PROBS:
        x[6, 9] = -0.5
        rows.append(6)
    return rows


def assert_invalid(out, label):
    """The declared outputs of an invalid row: token ``-1``, no validity, NaN log-probabilities."""
    for name, v in out.items():
        if name.startswith("samples"):
            assert bool((v == -1).all()), f"{label} {name}: {v.tolist()}"
        elif name.startswith("valid"):
            assert not bool(v.any()), f"{label} {name}"
        else:
            assert bool(torch.isnan(v).all()), f"{label} {name}: {v.tolist()}"


@pytest.mark.L0
@pytest.mark.parametrize("op", OPS, ids=_case_ids(OPS))
def test_replays_with_fresh_buffers_under_concurrent_work(sampling_device, op):
    """Eight executions on fixed inputs with fresh output buffers while another stream keeps the GPU busy give the same
    bytes for every output; PDL on and off give them too; the inputs (rows, keys, filter values, temperatures, ids) are
    never written."""
    b = batch(op, 37, seed=37)
    before = {name: v.clone() for name, v in b.items()}
    replayed = assert_replays(lambda: outputs(op, b), repeats=8, allowed_inf=ALLOWED_INF)
    for pdl in (True, False):
        assert_bitwise(outputs(op, b, enable_pdl=pdl), replayed, f"enable_pdl={pdl}")
    for name, v in b.items():
        assert torch.equal(before[name].view(torch.uint8), v.view(torch.uint8)), f"the input {name} was written"


@pytest.mark.L0
@pytest.mark.parametrize("op", OPS, ids=_case_ids(OPS))
def test_rows_are_independent_of_the_batch(sampling_device, op):
    """A row alone, packed with neighbours, reordered, duplicated and beside changed neighbours (other rows, keys, filter
    values, temperatures and ids; a NaN row, an all-zero or fully masked row, an infinite weight or logit, a negative
    weight) has the same bytes in every output. The full batch is wider than the GPU (the dispatcher's throughput regime)
    and the sub-batches narrower (its latency regime: other configurations). The changed rows give the declared invalid
    outputs. For the draws, an index gather (``indices``: per output row keys and temperatures, per source row filter
    values) gives the bytes of the gathered rows. An empty batch gives empty outputs."""
    _, N = CASES[op]
    M = sm_count(sampling_device) + 11
    b = batch(op, M, seed=N)
    full = outputs(op, b)
    assert all(v.shape == (M,) for v in full.values()), {name: tuple(v.shape) for name, v in full.items()}

    def sub(idx):
        return outputs(op, take(b, idx))

    for i in (0, M // 2, M - 1):
        assert_bitwise(sub([i]), rows_of(full, [i]), f"row {i} alone")
    perm = torch.randperm(M, generator=torch.Generator().manual_seed(7)).tolist()
    assert_bitwise(sub(perm), rows_of(full, perm), "reordered")
    for idx in ([3, 3, 9, 3], [M - 1, 0, M - 1], list(range(M - 37, M))):
        assert_bitwise(sub(idx), rows_of(full, idx), f"rows {idx[:5]}")

    # The neighbours change (their rows, keys and filter values); rows 1, 2, 5 and the tail do not.
    keep = [1, 2, 5] + list(range(M - 20, M))
    sel = torch.tensor(keep, device=sampling_device)
    c = batch(op, M, seed=N + 1)
    for name, v in c.items():
        v[sel] = b[name][sel]
    bad = make_degenerate(op, c)
    changed = outputs(op, c)
    assert_bitwise(rows_of(changed, keep), rows_of(full, keep), "neighbours changed")
    assert_invalid(rows_of(changed, bad), "a row outside the domain")

    if op in DRAWS:
        idx = torch.tensor([5, 0, M - 1, 5, 17, 2, 2, M - 1, 9], dtype=torch.int32, device=sampling_device)
        per_out = {name: v for name, v in batch(op, idx.numel(), seed=N + 2).items() if name in ("seed", "offset", "temperature")}
        gathered = outputs(op, {**b, **per_out}, indices=idx)
        direct = outputs(op, {**take(b, idx.tolist()), **per_out})
        assert_bitwise(gathered, direct, "index gather")

    empty = outputs(op, take(b, []))
    assert {name: (tuple(v.shape), v.dtype) for name, v in empty.items()} == {name: ((0,), v.dtype) for name, v in full.items()}


@pytest.mark.L0
@pytest.mark.parametrize("op", DRAWS, ids=_case_ids(DRAWS))
def test_the_key_not_the_slot_selects_the_draw(sampling_device, op):
    """The classes have no slot term: a row with its key (``seed``, ``offset``) and its filter values draws the same token
    and the same log-probabilities alone, at any slot of a batch of other rows, and at every slot of a batch of its own
    copies (a sampler keyed by ``curand_init(seed, slot, offset)`` draws at another uniform in every slot); the same row
    under other offsets draws other tokens, so the key does enter the draw."""
    M, r = 37, 5
    b = batch(op, M, seed=5)
    alone = outputs(op, take(b, [r]))
    for j in (0, 17, M - 1):
        idx = list(range(M))
        idx[j] = r
        assert_bitwise(rows_of(outputs(op, take(b, idx)), [j]), alone, f"row {r} at slot {j}")
    copies = outputs(op, take(b, [r] * M))
    assert_bitwise(copies, rows_of(alone, [0] * M), f"row {r} at every slot")
    other = take(b, [r] * M)
    other["offset"] = other["offset"] + torch.arange(M, device=sampling_device)
    drawn = outputs(op, other)["samples"]
    assert len(set(drawn.tolist())) > 1, f"{M} offsets of row {r} drew one token: the key does not enter the draw"


@pytest.mark.L0
@pytest.mark.parametrize("op", OPS, ids=_case_ids(OPS))
def test_golden(sampling_device, op):
    """One small integer-valued case per op (5 rows at the op's vocabulary and dtype; exact in every input dtype, with
    ties, zeros and, for logits, a masked tail), every output: replayed, equal to the exact CPU model, and compared with
    the committed bytes (skips until a baseline for this runtime is recorded). The numerical path each case pins: the plain
    draw over exactly widened weights (the canonical ``add.rn`` tree, the threshold ``mul.rn(u, S)``, the first positive
    crossing in tree order); the logits draw (the ``max.f32`` tree, ``ex2.approx.ftz`` weights at a per-row
    ``div.rn(LOG2E, T)``, the drawn token's ``lg2.approx.ftz`` log-probability); top-k's radix count selection with ties
    kept (two passes for 16-bit probabilities); top-p's 44-bit fixed-point mass selection; min-p's
    ``mul.rn(w_max, min_p)``; both orders of top-k + top-p over probabilities, and over logits at a scalar temperature (the
    host-formed scale) with both log-probabilities; the score form's kept-set log-probability with all three filters and
    no temperature (``-inf`` for a dropped id)."""
    dname, _ = CASES[op]
    b = batch(op, 5, seed=20261216, golden=True)
    out = assert_replays(lambda: outputs(op, b), repeats=4, allowed_inf=ALLOWED_INF)
    ref = reference(op, b)
    assert_bitwise({name: v.cpu() for name, v in out.items()}, ref, "exact CPU model")
    if "valid" in out:
        assert bool(out["valid"].all()), "every golden row is valid"
    if "log_probs" in out:  # the declared sentinel: -inf on the dropped id of row 1, finite at the rows' maxima
        lp = out["log_probs"].cpu()
        assert bool(torch.isneginf(lp[1])) and bool(torch.isfinite(lp[0::2]).all()), lp.tolist()
    assert_golden(f"bi_sampling_draw_{op}_{dname}", b, out, allowed_inf=ALLOWED_INF, baseline_dir=GOLDENS)


def _poison(t):
    """NaN for a float output, a token no draw returns (``-7``) for an integer one."""
    return t.fill_(float("nan")) if t.dtype.is_floating_point else t.fill_(-7)


@pytest.mark.L0
@pytest.mark.parametrize("op", OPS, ids=_case_ids(OPS))
def test_cuda_graph_capture_with_explicit_keys(sampling_device, op):
    """With explicit per-row keys (int64 ``(M,)`` tensors), per-row filter values in the kernel's dtypes, the op's
    temperature form and caller-owned outputs (``out=``, ``logprob_out=``, ``kept_logprob_out=``), a warm call allocates
    nothing and never synchronizes, eagerly and inside a CUDA-graph capture (both measured inside their region, the
    incoming sync-debug mode restored); replays read the keys, rows, filter values and temperatures at replay time and
    write, into the same buffers (poisoned before each replay), the eager allocating call's bytes for each new batch."""
    dev = sampling_device
    batches = [batch(op, 6, seed=60 + i) for i in range(4)]
    refs = [{name: v for name, v in outputs(op, bb).items() if not name.startswith("valid")} for bb in batches]
    cap = {name: v.clone() for name, v in batches[0].items()}
    bufs = {name: torch.empty_like(v) for name, v in refs[0].items()}

    outputs_into(op, cap, bufs)
    torch.cuda.synchronize(dev)
    assert_bitwise({name: v.clone() for name, v in bufs.items()}, refs[0], f"{op} warm call into caller buffers")
    alloc_before = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
    prev_sync = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        outputs_into(op, cap, bufs)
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
                outputs_into(op, cap, bufs)
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync)
            assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == alloc_cap, "the captured call allocated"
        torch.cuda.current_stream(dev).wait_stream(cap_stream)
        for i in (1, 2, 3, 0):
            for name, v in cap.items():
                v.copy_(batches[i][name])
            for v in bufs.values():
                _poison(v)
            graph.replay()
            torch.cuda.synchronize(dev)
            assert_bitwise({name: v.clone() for name, v in bufs.items()}, refs[i], f"{op} replay of batch {i}")
    finally:
        graph.reset()


@pytest.mark.L0
@pytest.mark.parametrize("op", DRAWS, ids=_case_ids(DRAWS))
def test_generator_keys_are_refused_inside_a_capture(sampling_device, op):
    """Inside a CUDA-graph capture, a draw whose key would come from a generator -- an explicit or the default one,
    without both ``seed`` and ``offset`` -- raises ``ValueError`` naming ``seed`` and ``offset`` (the graph replays the
    captured launch, so every replay would draw at the one capture-time key); neither generator advances and the capture
    stays valid. The same call draws outside a capture; explicit per-row keys are captured
    (``test_cuda_graph_capture_with_explicit_keys``)."""
    dev = sampling_device
    b = batch(op, 1, seed=11)
    g = torch.Generator(device=dev).manual_seed(5)
    eager = outputs(op, b, keys=dict(generator=g))  # one output row: the generator's reserved pair is its key
    assert int(eager["samples"][0]) >= 0
    default = torch.cuda.default_generators[dev.index]
    states = (g.get_state(), default.get_state())
    marker = torch.zeros(1, device=dev)
    cap_stream = torch.cuda.Stream(device=dev)
    graph = torch.cuda.CUDAGraph()
    try:
        cap_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.graph(graph, stream=cap_stream):
            marker.add_(1.0)
            for keys in (dict(generator=g), {}, dict(seed=7, generator=g), dict(offset=7, generator=g)):
                with pytest.raises(ValueError, match="seed") as err:
                    outputs(op, b, keys=keys)
                assert "offset" in str(err.value), str(err.value)
        torch.cuda.current_stream(dev).wait_stream(cap_stream)
        graph.replay()
        torch.cuda.synchronize(dev)
        assert float(marker[0]) == 1.0, "the capture recorded the work around the refused calls"
    finally:
        graph.reset()
    assert torch.equal(g.get_state(), states[0]), "a refused call advanced the generator"
    assert torch.equal(default.get_state(), states[1]), "a refused call advanced the default generator"
