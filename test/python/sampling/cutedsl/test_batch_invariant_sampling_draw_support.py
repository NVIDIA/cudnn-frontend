# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's tests/utils/test_batch_invariant_sampling_draw_support.py (e9d1911de3dc).

"""``cudnn.ops.sampling.top_k_from_probs_forward`` / ``top_p_from_probs_forward`` /
``min_p_from_probs_forward`` / ``top_k_top_p_from_probs_forward`` /
``top_k_top_p_from_logits_forward(..., batch_invariant=True)``: the truncated draw -- the support class
``support.row.v1``'s kept set, then the draw class ``sample.icdf.v1`` over the kept weights, in one launch (the generic
entry ``draw_support_api.draw_support``); and ``log_probs_forward(..., top_k= / top_p= / min_p=)``, the kept-set
log-probability (the score form, ``draw_support_api.kept_log_probs``).

Device-free: the pinned receipts (the two classes' fingerprints joined; the dimensions move them, the parameter values do
not), the exact model is the support model then the draw model over the masked row, the support model's declared
properties (top-k an upward-closed cut with ties, top-p reaching its fixed-point target minimally, the two orders, min-p
on the row maximum, the exact fixed point, the renormalisation term, the tiny-sum / ``p >= 1`` / NaN rules), the support
dispatcher's membership over the grid and four SM counts, the error contract (``batch_invariant`` other than ``True``
raises before anything is written), the kernel's PTX (only the declared forms). On an SM100 / SM103 / SM107 device with
the CuTe DSL: tokens, validity and the kept mass bitwise against the exact model for probability and logits inputs (with
the drawn token's log-probability under the full distribution and under the kept set), f32 / bf16 / f16, every filter
set and both orders, across single-CTA / cluster / staged members and the dispatcher's picks; the composition equals the
support's mask then the plain draw over the masked weights, the five public ops equal the generic entry (the logits op
with its temperature and its two log-probabilities), the token's full-distribution log-probability is
``log_probs_forward`` at the token and the kept one the support's renormalised log-probability there (R4); the index
gather; the generator-only call shape (the pair reserved as the operator's own path reserves it: 32 per row for the
rejection samplers, one for min-p) and the key forms; batch invariance the way the operator's kernels were probed (a row
alone == at slot 5 of 64 == at slot 5 of 8; a permutation moves no token) and sub-batches; degenerate parameters and
invalid rows; the drawn distribution against the kept set's renormalisation; the selection's placements (the early
finish, the list mode) pinned against the plain passes on every output; SM-count independence where the picks differ;
determinism, CUDA-graph replay (no host synchronisation inside the capture) and PDL; the scalar-filter cache across
streams; caller-owned outputs; 3-D inputs, views, M = 0; the big vocabulary; the kept-set log-probability against the
exact model and the sampler; with FlashInfer installed, its batch-invariant truncated draws, kept-set log-probabilities
and receipts bit for bit.

L0 holds the device-free tests and the device tests at the dispatcher's pick (the single-CTA vocabulary for the exact-model
cells); L1 the member sweeps with the picks at every vocabulary (the cluster picks of 32768 among them), the 152064-token
vocabulary, the placement matrix and the list path at large vocabularies.
"""

import inspect
import sys

import pytest
import torch

import cudnn
import sampling_draw_reference as DR
from cudnn.quantize.batch_invariant.fp_interface import exact as fp32
from cudnn.sampling.batch_invariant import classes as CL
from cudnn.sampling.batch_invariant import schedule as C
from cudnn.sampling.batch_invariant import sterm as term
from cudnn.sampling.batch_invariant import stream
from cudnn.sampling.batch_invariant import support_schedule as DS
from cudnn.sampling.batch_invariant import support_spec as SS
from cudnn.sampling.batch_invariant.support_spec import Filters
from determinism_utils import assert_bitwise
from sampling_draw_common import (
    DS as _DS,
    PDL as _PDL,
    SM_COUNTS,
    bad_ptx_ops,
    compile_device_free,
    logits,
    public_name,
    require_dsl,
    sm_split_cells,
)
from sampling_reference import row_sum
from sampling_support_reference import (
    kept_log_probs_reference,
    support_reference,
    support_row,
    top_p_threshold,
)

DT = [torch.float32, torch.bfloat16]
#: The exact-model tests run the third input dtype too; the rest of the suite covers f32 / bf16.
DT_MODEL = DT + [torch.float16]
#: One block, a partial block (an odd vocabulary), an odd long one, a long one.
NS = [64, 1000, 4097, 32768]
#: The vocabulary of the L0 cells (the single-CTA pick). The L1 cells run the pick too, so the cluster picks of 32768 are
#: checked there; at L0 the determinism suite's goldens compare cluster picks with the exact model.
NS_L0 = (1000,)
N_BIG = 152064
SETS = {
    "k": Filters(top_k=1),
    "p": Filters(top_p=1.0),
    "m": Filters(min_p=0.0),
    "kp": Filters(top_k=1, top_p=1.0),
    "kpj": Filters(top_k=1, top_p=1.0, order="joint"),
    "kpm": Filters(top_k=1, top_p=1.0, min_p=0.0),
}
SETS_BY_N = {
    64: ("k", "kpm"),
    1000: ("kp", "m"),
    4097: ("kpj", "p"),
    32768: ("kpm", "k"),
}
#: The grid searched for a cell at which the SM counts split the support dispatcher's pick (``sm_split_cells``): a long
#: vocabulary, row counts below and between the parts' SM counts.
SM_SPLIT_GRID = ((32768,), (24, 180))
#: The placement test: its vocabularies, rows and filter sets.
EF_NS = (1000, 32768)
EF_M = 24
EF_SETS = ("k", "p", "kp", "kpj", "kpm")
ENTRIES = (
    "top_k_sampling_from_probs",
    "top_p_sampling_from_probs",
    "min_p_sampling_from_probs",
    "top_k_top_p_sampling_from_probs",
    "top_k_top_p_sampling_from_logits",
)


# ------------------------------------------------------------------------------------------------ helpers
def _cells(ns, ns_l0, dts=DT_MODEL):
    """``(dtype, N, sweep)``: an L0 cell checks the dispatcher's pick at the vocabularies of ``ns_l0``; an L1 cell sweeps
    the sampled members too, at every vocabulary of ``ns``."""
    cells = []
    for N in ns:
        for dt in dts:
            if N in ns_l0:
                cells.append(pytest.param(dt, N, False, marks=pytest.mark.L0, id=f"{_DS[dt]}-{N}-pick"))
            cells.append(pytest.param(dt, N, True, marks=pytest.mark.L1, id=f"{_DS[dt]}-{N}-members"))
    return cells


def _configs(N, eb, k=3):
    """Members with a share of at most 256 elements per thread whose staged tile fits the budget (the support kernel's
    space): a single-CTA, a cluster, a staged, a wide single-CTA and a re-read member."""
    cfgs = [
        c for c in C.all_valid_configs(N, eb) if c.elems_per_thread(N) <= 256 and c.rows_per_cta == 1 and c.blocks_per_cta(N) * C.BLOCK * eb <= C.SMEM_BUDGET
    ]
    picks = (
        cfgs[:1]
        + [c for c in cfgs if c.cluster > 1][:1]
        + [c for c in cfgs if c.stage == "smem"][:1]
        + [c for c in cfgs if c.threads_per_row >= 512 and c.cluster == 1][:1]
        + [c for c in cfgs if c.stage == "reread"][:1]
    )
    return list(dict.fromkeys(picks))[:k]


def weights(M, N, dtype, seed=0, device="cuda"):
    """Weights with zeros (every seventh element), ties at the top of row 0, an all-zero row 5 and a one-hot row 7."""
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(M, N, generator=g) ** 3
    w[:, ::7] = 0.0
    w[0, 1] = w[0, 2] = w[0].max() * 1.5
    if M > 5:
        w[5] = 0.0
    if M > 7:
        w[7] = 0.0
        w[7, 11] = 1.0
    return w.to(dtype).to(device)


def tied_logits(M, N, dtype, seed=0):
    """The shared helper's adversarial logits with a three-way tie at the top of row 1."""
    x = logits(M, N, dtype, seed=seed).float()
    x[1, :3] = x[1].max() + 1.0
    return x.to(dtype).cuda()


def keys(M, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randint(-(2**62), 2**62, (M,), generator=g).cuda(),
        torch.randint(0, 2**40, (M,), generator=g).cuda(),
    )


def uniform_rows(M, seed=0, scale=1.0, shift=0.0):
    """``scale * U(0, 1) + shift`` per row, built on the CPU (temperatures, min-p values)."""
    return (torch.rand(M, generator=torch.Generator().manual_seed(seed)) * scale + shift).cuda()


def params(fset, M, N, seed=0):
    """Per-row parameters of the filter set (``k = 1`` / ``N`` / ``0`` and ``p = 0`` / ``1`` among them) as the entry's
    keyword arguments and as the model's per-row :class:`Filters`."""
    g = torch.Generator().manual_seed(seed)
    ks = torch.randint(1, max(2, N // 2), (M,), generator=g)
    ks[0] = 1
    if M > 2:
        ks[2] = N
    if M > 3:
        ks[3] = 0
    ps = torch.rand(M, generator=g)
    if M > 1:
        ps[1] = 0.0
    if M > 2:
        ps[2] = 1.0
    ms = torch.rand(M, generator=g) * 0.5
    f = SETS[fset]
    kw = {"order": f.order}
    if f.top_k is not None:
        kw["top_k"] = ks.to(torch.int32).cuda()
    if f.top_p is not None:
        kw["top_p"] = ps.cuda()
    if f.min_p is not None:
        kw["min_p"] = ms.cuda()
    filters = [
        Filters(
            top_k=int(ks[i]) if f.top_k is not None else None,
            top_p=float(ps[i]) if f.top_p is not None else None,
            min_p=float(ms[i]) if f.min_p is not None else None,
            order=f.order,
        )
        for i in range(M)
    ]
    return kw, filters


def probs_draw(w, s, o, **kw):
    """The generic entry (``draw_support_api.draw_support``) on weights with the public entries' PDL choice."""
    from cudnn.sampling.batch_invariant.draw_support_api import draw_support

    return draw_support(w, s, o, enable_pdl=_PDL, **kw)


def logits_draw(x, s, o, **kw):
    from cudnn.sampling.batch_invariant.draw_support_api import draw_support

    return draw_support(x, s, o, from_logits=True, enable_pdl=_PDL, **kw)


def sample(op, *args, **kw):
    """The public op of ``op`` (:func:`public_name`) under the flag: its ``TupleDict`` (``samples[, logp][, kept_logp][, valid]``)."""
    return getattr(cudnn.ops.sampling, public_name(op))(*args, batch_invariant=True, **kw)


def log_probs(x, token_ids, temperature=None, **kw):
    """The row op's log-probabilities under the flag (``log_probs_forward``; with a filter, the kept-set value)."""
    return cudnn.ops.sampling.log_probs_forward(x, token_ids, temperature, batch_invariant=True, **kw)["log_probs"]


def _bits(t):
    return torch.nan_to_num(t.cpu(), 0.0).view(torch.int32)


def _same_nan(a, b, what):
    a, b = a.cpu(), b.cpu()
    assert torch.equal(torch.isnan(a), torch.isnan(b)) and torch.equal(_bits(a), _bits(b)), what


def _same(r, ref, lp=False, label="", lpk=False):
    assert torch.equal(r["samples"].cpu().long(), ref["samples"]), f"{label} token"
    assert torch.equal(r["valid"].cpu(), ref["valid"]), f"{label} valid"
    _same_nan(r["mass"], ref["mass"], f"{label} mass")
    if lp:
        _same_nan(r["logp"], ref["logprobs"], f"{label} logprob (full distribution)")
    if lpk:
        _same_nan(r["kept_logp"], ref["kept_logprobs"], f"{label} kept logprob")


# ------------------------------------------------------------------------------------------------ device-free
@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_fingerprints_are_pinned():
    """The receipts: the five entries name the composition and their fingerprints join the draw class's (the tree the
    kept mass and the prefixes are read from) with the support class's (the kept set); the dimensions move them (the
    vocabulary, the dtype, the order, the weight form), the parameter values do not."""
    pins = {
        "top_k_sampling_from_probs": "sample-icdf-f2947e7df54776f2+support-row-0ee75ed8feeed558",
        "top_p_sampling_from_probs": "sample-icdf-f2947e7df54776f2+support-row-57019f67170488a7",
        "min_p_sampling_from_probs": "sample-icdf-f2947e7df54776f2+support-row-df29dce700e84519",
        "top_k_top_p_sampling_from_probs": "sample-icdf-f2947e7df54776f2+support-row-012a346dec8b8fe2",
        "top_k_top_p_sampling_from_logits": "sample-icdf-5d0ecdc7569e9635+support-row-2de73f721e6ad273",
    }
    for op in ENTRIES:
        assert CL.class_name(op) == "sample.icdf.v1+support.row.v1"
        assert CL.fingerprint(op, N=1000, dtype="bf16") == pins[op]
    assert (
        CL.fingerprint(
            "top_k_top_p_sampling_from_probs",
            N=1000,
            dtype="bf16",
            filter_apply_order="joint",
        )
        == "sample-icdf-f2947e7df54776f2+support-row-4356219c7e86c68d"
    )
    draw_fp = CL.fingerprint("sampling_from_probs", N=1000, dtype="bf16")
    sup_fp = SS.spec_fingerprint(Filters(top_k=1), 1000, False, "bf16")
    assert CL.fingerprint("top_k_sampling_from_probs", N=1000, dtype="bf16") == (f"{draw_fp}+{sup_fp}")
    assert CL.fingerprint("top_k_top_p_sampling_from_logits", N=1000, dtype="bf16").startswith(
        CL.fingerprint("sampling_from_logits", N=1000, dtype="bf16") + "+"
    )
    # a temperature in the scale: both halves embed `c`, so another receipt (the op's `temperature=` keyword)
    fl_t = CL.fingerprint("top_k_top_p_sampling_from_logits", N=1000, dtype="bf16", temperature=True)
    assert fl_t == "sample-icdf-ce7d921bf6afce4b+support-row-379e5bbe6455d9ce"
    assert fl_t != pins["top_k_top_p_sampling_from_logits"]
    assert fl_t.endswith("+" + SS.spec_fingerprint(Filters(top_k=1, top_p=1.0), 1000, True, "bf16", True))
    assert CL.fingerprint("top_k_top_p_sampling_from_logits", N=1000, dtype="bf16", temperature=False) == pins["top_k_top_p_sampling_from_logits"]
    k_bf16 = CL.fingerprint("top_k_sampling_from_probs", N=1000, dtype="bf16")
    assert k_bf16 != CL.fingerprint("top_k_sampling_from_probs", N=1000, dtype="f32")
    assert k_bf16 != CL.fingerprint("top_k_sampling_from_probs", N=1001, dtype="bf16")
    assert k_bf16 != CL.fingerprint("top_p_sampling_from_probs", N=1000, dtype="bf16")
    assert sup_fp == SS.spec_fingerprint(Filters(top_k=7), 1000, False, "bf16")
    with pytest.raises(TypeError):
        CL.fingerprint("top_k_sampling_from_probs", N=1000)
    with pytest.raises(ValueError):
        CL.fingerprint("top_k_sampling_from_probs", N=1000, dtype="f64")
    for op in ("top_k_renorm_probs", "top_p_renorm_probs", "top_k_mask_logits"):
        with pytest.raises(ValueError, match=op):  # the renormalisation entries have no batch-invariant class
            CL.class_name(op)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_model_is_the_support_then_the_draw_over_the_kept_weights():
    """The exact model composes the two classes' models: the support row's mask, then the draw row over the masked
    weights at the row's uniform; the drawn token is kept; nothing kept (``k = 0``, an all-zero row) is invalid."""
    N, M = 1000, 6
    w = weights(M, N, torch.float32, device="cpu")
    filters = [
        Filters(top_k=5),
        Filters(top_p=0.5),
        Filters(min_p=0.1),
        Filters(top_k=0),
        Filters(top_k=3, top_p=0.9, order="joint"),
        Filters(top_k=N),
    ]
    seeds, offs = list(range(M)), [7] * M
    ref = DR.draw_support_reference(w, seeds, offs, filters)
    for r in range(M):
        res = support_row(w[r], N, filters[r])
        wk = torch.where(res["mask"], w[r], torch.zeros_like(w[r]))
        u = stream.uniform32(stream.words(seeds[r], offs[r], 0)[0])
        tok, ok, mass, _ = DR.draw_row(wk, N, u)
        assert int(ref["samples"][r]) == tok and bool(ref["valid"][r]) == ok
        assert ref["mass"][r].item() == torch.tensor(mass, dtype=torch.float32).item()
        assert ref["u"][r].item() == torch.tensor(u, dtype=torch.float32).item()
        if ok:
            assert bool(res["mask"][tok])
    assert not bool(ref["valid"][3]) and int(ref["samples"][3]) == -1
    assert not bool(ref["valid"][5]) and int(ref["samples"][5]) == -1
    assert bool(ref["valid"][[0, 1, 2, 4]].all())
    # k = N keeps everything: the plain draw's model
    plain = DR.draw_reference(w[5:6], seeds[5:6], offs[5:6])
    assert int(plain["samples"][0]) == -1  # the all-zero row is invalid there too
    plain = DR.draw_reference(w[0:1], seeds[0:1], offs[0:1])
    full = DR.draw_support_reference(w[0:1], seeds[0:1], offs[0:1], [Filters(top_k=N)])
    assert int(plain["samples"][0]) == int(full["samples"][0])


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_unsupported_inputs_raise_before_any_kernel():
    """A CPU tensor is outside the classes (the error names them); so are an unknown filter order, a ``None`` for a
    filter the two-filter ops require, and more output rows than one launch covers: the truncated-draw kernel launches
    one cluster per output row along grid X, with no grid-stride loop, and CUDA's grid X stops at ``2^31 - 1`` (checked
    on the host, no tensor of that many rows)."""
    from cudnn.sampling.batch_invariant._support import BatchInvariantUnsupportedError
    from cudnn.sampling.batch_invariant.api import LSE_ROW_ARCHS
    from cudnn.sampling.batch_invariant.draw_api import check_draw_launch_grid
    from cudnn.sampling.batch_invariant.draw_support_api import CLASS, SUPPORT_ARCHS, draw_support

    # the directory's device gate (``sampling_device``) is the class's
    assert CLASS == CL.class_name("top_k_sampling_from_probs") and tuple(SUPPORT_ARCHS) == LSE_ROW_ARCHS
    x = torch.rand(4, 64, dtype=torch.bfloat16)
    s = torch.zeros(4, dtype=torch.int64)
    with pytest.raises(BatchInvariantUnsupportedError, match="support.row"):
        sample("top_k_sampling_from_probs", x, 5, seed=s, offset=s)
    with pytest.raises(BatchInvariantUnsupportedError, match="sample.icdf"):
        sample("top_p_sampling_from_probs", x, 0.5, seed=s, offset=s)
    with pytest.raises(BatchInvariantUnsupportedError, match="support.row"):
        sample("min_p_sampling_from_probs", x, 0.1, seed=s, offset=s)
    with pytest.raises(BatchInvariantUnsupportedError, match="support.row"):
        sample("top_k_top_p_sampling_from_probs", x, 5, 0.5, seed=s, offset=s)
    with pytest.raises(BatchInvariantUnsupportedError, match="support.row"):
        sample("top_k_top_p_sampling_from_logits", x, 5, 0.5, seed=s, offset=s)
    with pytest.raises(BatchInvariantUnsupportedError, match="sample.icdf"):
        draw_support(x.double(), s, s, top_k=5)
    with pytest.raises(BatchInvariantUnsupportedError, match="support.row"):
        sample("top_k_sampling_from_probs", x.double(), 5, seed=s, offset=s)
    with pytest.raises(ValueError, match="Invalid filter_apply_order"):
        sample("top_k_top_p_sampling_from_probs", x, 5, 0.5, filter_apply_order="p_first", seed=s, offset=s)
    with pytest.raises(ValueError, match="Invalid filter_apply_order"):
        sample("top_k_top_p_sampling_from_logits", x, 5, 0.5, filter_apply_order="p_first", seed=s, offset=s)
    for op in ("top_k_top_p_sampling_from_probs", "top_k_top_p_sampling_from_logits"):  # both filters are required
        for args, missing in (((None, 0.5), "top_k"), ((5, None), "top_p"), ((None, None), "top_k")):
            with pytest.raises(ValueError, match=f"{missing} is None"):
                sample(op, x, *args, seed=s, offset=s)
    assert SS.Filters(top_k=3).name == "k" and SS.Filters(top_p=0.5, min_p=0.1, order="joint").name == "pm_joint"
    with pytest.raises(ValueError, match="order"):
        Filters(top_k=1, order="first")
    with pytest.raises(BatchInvariantUnsupportedError, match=r"support\.row\.v1.*2\^31 - 1"):
        check_draw_launch_grid(C.parse_config("T32_R1_V1"), 2**32 + 1, CLASS)  # 2^32 + 1 rows at N = 1
    # explicit members (the dispatcher's picks at these vocabularies), so that a tuning change cannot move the cases;
    # launched: the CTAs of one output row along grid X
    for desc, N, launched in (
        ("T256_R1_V1", 4097, 1),  # one CTA per row
        ("T256_R1_V8_C4", 32768, 4),  # a cluster of four CTAs
        ("T256_R1_V8_C16", 151936, 16),  # the largest cluster
    ):
        cfg = C.parse_config(desc)
        cfg.validate(N, 2)
        top = (2**31 - 1) // launched  # the most rows one launch covers
        check_draw_launch_grid(cfg, top, CLASS)
        with pytest.raises(BatchInvariantUnsupportedError, match=r"2\^31 - 1"):
            check_draw_launch_grid(cfg, top + 1, CLASS)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("op", ENTRIES)
def test_batch_invariant_other_than_true_raises(op, monkeypatch):
    """The public ops serve ``batch_invariant=True`` only: the default, ``False`` and every other value raise the class's
    error naming the keyword before anything is read or written (a caller-owned output keeps its contents); so do the
    row op's filter keywords. The refusal is the row ops' own helper (``api._keyword_error``), given the classes' name."""
    from cudnn.sampling.batch_invariant import api as sapi
    from cudnn.sampling.batch_invariant._support import BatchInvariantUnsupportedError
    from cudnn.sampling.batch_invariant.draw_support_api import CLASS

    fn = getattr(cudnn.ops.sampling, public_name(op))
    x = torch.rand(4, 64, dtype=torch.bfloat16)
    s = torch.arange(4, dtype=torch.int64)
    filters = {"top_k": (5,), "top_p": (0.5,), "min_p": (0.1,), "top_k_top_p": (5, 0.5)}[op.split("_sampling")[0]]
    out = torch.full((4,), -7, dtype=torch.int32)
    for kw in ({}, {"batch_invariant": False}, {"batch_invariant": None}, {"batch_invariant": 1}, {"batch_invariant": "True"}):
        with pytest.raises(BatchInvariantUnsupportedError, match="batch_invariant"):
            fn(x, *filters, seed=s, offset=s, out=out, **kw)
    assert out.tolist() == [-7] * 4
    lp_out = torch.full((4,), -7.0)
    for kw in ({}, {"batch_invariant": False}):
        with pytest.raises(BatchInvariantUnsupportedError, match="batch_invariant"):
            cudnn.ops.sampling.log_probs_forward(x, s, top_k=5, out=lp_out, **kw)
    assert lp_out.tolist() == [-7.0] * 4
    calls = []
    helper = sapi._keyword_error
    monkeypatch.setattr(sapi, "_keyword_error", lambda *a: calls.append(a) or helper(*a))
    with pytest.raises(BatchInvariantUnsupportedError):
        fn(x, *filters, seed=s, offset=s)
    assert calls == [(public_name(op), False, CLASS)], calls


# ------------------------------------------------------------------------------------------------ the support model
def _row(N=1000, seed=0):
    """A CPU weight row with two tied maxima, a third value and zeros every 97th element (the model's property tests)."""
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(N, generator=g).to(torch.float32) * 0.01
    w[10] = 0.3
    w[20] = 0.3
    w[30] = 0.2
    w[::97] = 0.0
    return w


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_support_fingerprints_are_pinned():
    """The support class's own receipts (the half the truncated samplers' and ``log_probs``' receipts carry): the filter
    set, the selection rules, the vocabulary's sum tree, the weight form and the output format are hashed; the dimensions
    move them, the parameter values do not."""
    f = SS.spec_fingerprint
    assert f(Filters(top_k=1), 1000, False, "bf16") == "support-row-0ee75ed8feeed558"
    assert f(Filters(top_p=1.0), 1000, False, "bf16") == "support-row-57019f67170488a7"
    assert f(Filters(top_k=1), 1000, True, "bf16") == "support-row-a01d6d83330b932c"
    assert CL._support_fingerprint(1000, torch.bfloat16, Filters(top_k=1), False) == f(Filters(top_k=1), 1000, False, "bf16")
    assert f(Filters(top_k=1), 1000) != f(Filters(top_p=0.5), 1000)
    assert f(Filters(top_k=1, top_p=0.5), 1000) != f(Filters(top_k=1, top_p=0.5, order="joint"), 1000)
    assert f(Filters(top_k=1), 1000) != f(Filters(top_k=1), 1001)
    assert f(Filters(top_k=1), 1000, False) != f(Filters(top_k=1), 1000, True)
    assert f(Filters(top_k=1), 1000, False, "f32") != f(Filters(top_k=1), 1000, False, "bf16")
    assert "ties-kept" in SS.SELECT_RULE and "trunc(p*2^44)" in SS.SELECT_RULE
    with pytest.raises(ValueError):
        CL._support_fingerprint(1000, "f64", Filters(top_k=1), False)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("k", [0, 1, 2, 3, 17, 500, 999, 1000, 5000])
def test_top_k_is_an_upward_closed_cut_with_ties(k):
    w = _row()
    r = support_row(w, w.numel(), Filters(top_k=k))
    thr = r["threshold"]
    assert bool(((w >= thr) == r["mask"]).all())
    if k <= 0:
        assert r["count"] == 0
    elif k >= w.numel():
        assert r["count"] == w.numel()
    else:
        # at least k kept, and dropping the threshold value would leave fewer than k
        assert r["count"] >= k and int((w > thr).sum()) < k
    assert support_row(w, w.numel(), Filters(top_k=1))["count"] == 2  # the tied maxima


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("p", [0.0, 0.1, 0.5, 0.9, 0.999, 1.0])
def test_top_p_reaches_the_target_mass_minimally(p):
    w = _row()
    N = w.numel()
    r = support_row(w, N, Filters(top_p=p))
    thr = r["threshold"]
    assert bool(((w >= thr) == r["mask"]).all())
    scale = SS.fixed_scale(r["S"])
    q = torch.tensor([SS.fixed_weight(float(x), scale) for x in w.tolist()], dtype=torch.int64)
    target = SS.fixed_target(p)
    kept_mass = int(q[r["mask"]].sum())
    assert kept_mass >= target or r["count"] == int((w > 0).sum())  # reached, or everything positive is kept
    if p >= 1.0:
        assert r["count"] == int((w > 0).sum())  # the filter off: every positive weight
    if r["count"] and thr < float("inf") and target > 0:
        assert int(q[w > thr].sum()) < target  # the next cut up would miss the target
    assert not bool(r["mask"][w == 0].any())  # zero weights are never kept


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_orders_differ_as_declared():
    w = _row()
    N = w.numel()
    a = support_row(w, N, Filters(top_k=50, top_p=0.5))
    b = support_row(w, N, Filters(top_k=50, top_p=0.5, order="joint"))
    assert a["count"] == 3 and b["count"] == 50  # top-p on the kept 50 vs the intersection
    assert bool((a["mask"] & ~b["mask"]).sum() == 0)  # top_k_first's set is within the joint set here
    for r in (
        a,
        b,
        support_row(w, N, Filters(top_k=50, top_p=0.5, min_p=0.1, order="joint")),
    ):
        assert bool(((w >= r["threshold"]) == r["mask"]).all())  # the effective threshold cuts the mask


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_min_p_uses_the_row_maximum():
    w = _row()
    r = support_row(w, w.numel(), Filters(min_p=0.5))
    assert r["threshold"] == fp32.mul(0.3, fp32.to_f32(0.5)) and r["count"] == 3
    r = support_row(w, w.numel(), Filters(min_p=0.5), w_max=1.0)  # logits: e_max = 1 by the shift
    assert r["threshold"] == 0.5 and r["count"] == 0


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_fixed_point_mass_is_exact_and_declared():
    S = 5.7959
    scale = SS.fixed_scale(S)
    assert scale == fp32.div(float(1 << SS.FIX_BITS), S)
    assert SS.fixed_weight(0.3, scale) == int(fp32.mul(0.3, scale)) and SS.fixed_weight(0.0, scale) == 0
    assert SS.fixed_target(1.0) == SS.UNREACHABLE
    assert SS.fixed_target(0.5) == 1 << (SS.FIX_BITS - 1) and SS.fixed_target(0.0) == 0


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_model_rows_and_renormalisation():
    """The model over rows with per-row filters; the kept set's renormalised probabilities (the distribution the draw
    samples) are ``lse.row``'s prob chain over the kept mass (``cvt(mul(w, div(1, mass)))``, +0 elsewhere, in the input
    dtype); the term is the spec's."""
    from cudnn.sampling.batch_invariant.draw_spec import DrawSpec

    w = torch.stack([_row(300, 1), _row(300, 2)])
    r = support_reference(w, [Filters(top_k=5), Filters(top_p=0.3)])
    assert r["mask"].shape == (2, 300) and r["count"].tolist()[0] >= 5
    wb = w.to(torch.bfloat16)
    r = support_reference(wb, [Filters(top_k=5), Filters(top_p=0.3)])
    assert r["probs"].dtype == torch.bfloat16
    for i in range(2):
        inv = fp32.div(1.0, float(r["mass"][i]))
        want = torch.where(
            r["mask"][i],
            torch.mul(wb[i].float(), torch.tensor(inv, dtype=torch.float32)),
            torch.zeros(300),
        ).to(torch.bfloat16)
        assert torch.equal(r["probs"][i], want)
        assert abs(float(r["probs"][i].float().sum()) - 1.0) < 2e-2  # bf16 outputs: renormalised within rounding
    sx = term.sexpr(SS.renorm_term(40, [True] * 40, 3))
    assert sx.startswith("(mul (div (const 1.0) (add") and sx.endswith("(x 3))")  # mul(x_3, div(1, mass tree))
    # keeping everything is the draw's total (Lean: massTree_all)
    assert term.sexpr(SS.mass_term(40, [True] * 40)) == term.sexpr(DrawSpec(40).total(0))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_model_tiny_sum_p_ge_1_and_nan_rows():
    """A row whose sum is below ~2^-84 overflows the fixed-point scale: top-p keeps nothing (threshold +inf, mass 0: the
    row invalid) while top-k and min-p, which have no scale, keep what they keep; ``p >= 1`` keeps every positive weight
    directly; a NaN weight makes the mass NaN (the row invalid); the dispatcher refuses a row no member stages."""
    N = 1000
    w = torch.rand(N, generator=torch.Generator().manual_seed(4)) ** 3
    w[::7] = 0.0
    tiny = w * 2.0**-100
    S_tiny = row_sum(tiny, N)
    assert 0.0 < S_tiny < 2.0**-84
    assert top_p_threshold(tiny, 0.5, S_tiny) == float("inf")
    assert support_row(tiny, N, Filters(top_p=0.5))["mass"] == 0.0
    assert float(support_row(tiny, N, Filters(top_k=5))["mass"]) > 0.0  # type: ignore[arg-type]
    assert float(support_row(tiny, N, Filters(min_p=0.1))["mass"]) > 0.0  # type: ignore[arg-type]
    pos = w[w > 0]
    assert top_p_threshold(w, 1.0, row_sum(w, N)) == float(pos.min())
    assert top_p_threshold(w, 1.5, row_sum(w, N)) == float(pos.min())
    nan_row = w.clone()
    nan_row[3] = float("nan")
    assert torch.isnan(torch.tensor(support_row(nan_row, N, Filters(top_k=5))["mass"]))
    assert torch.isnan(torch.tensor(support_row(nan_row, N, Filters(top_p=0.5))["mass"]))
    with pytest.raises(ValueError, match="no configuration"):
        DS.support_config(1 << 20, 1, 4, 148)
    DS.support_config(1 << 20, 1, 2, 148)  # the bf16 row of the same vocabulary fits


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_model_empty_selection_gives_shaped_empties():
    """``support_reference`` on no rows (``rows=[]`` or a ``(0, N)`` input) returns shaped empty outputs; the kept
    log-probability model of no rows is an empty fp32 vector."""
    N = 64
    for x, kw in ((torch.rand(3, N), dict(rows=[])), (torch.rand(0, N), {})):
        r = support_reference(x, [], **kw)
        assert r["mask"].shape == (0, N) and r["probs"].shape == (0, N)
        assert r["mass"].shape == (0,) and r["count"].shape == (0,)
    r = support_reference(torch.randn(0, N), [], from_logits=True)
    assert r["logprobs"].shape == (0, N) and r["masked_logits"].shape == (0, N)
    assert kept_log_probs_reference(torch.randn(0, N), [], []).shape == (0,)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_dispatcher_picks_are_members_of_the_space():
    """R3 membership: every pick of the support's closed-form dispatcher, over the grid, both element widths and the
    SM counts of the SM100 / SM103 / SM107 parts, is a member of the enumerated space at one row per CTA whose staged
    share fits the budget."""
    for N in (8, 64, 1000, 4097, 32000, 32768, 128256, 152064, 65537, 262145):
        for eb in (2, 4):
            members = set(C.all_valid_configs(N, eb))
            for M in (1, 4, 37, 256, 4096):
                for sm in SM_COUNTS:
                    cfg = DS.support_config(N, M, eb, sm)
                    assert cfg in members and cfg.rows_per_cta == 1, (N, eb, M, sm, cfg.describe())
                    assert cfg.blocks_per_cta(N) * C.BLOCK * eb <= C.SMEM_BUDGET, (N, eb, M, sm, cfg.describe())
                    assert cfg.vec_elems <= C.max_vec_elems(N, eb)


# The admitted PTX forms (the row kernels' suite); the cases: probabilities under top-k + top-p on a single CTA (the mass
# selection with its early finish), logits under all three filters on a cluster with a per-row temperature, the gather and
# the token's log-probability.
IR_CASES = [
    # (dtype, N, config, logits, filters, per-row temperature, gather, full log-probability, kept log-probability)
    ("f32", 4096, (128, 1, 4), False, "kp", False, False, False, False),
    ("bf16", 32768, (64, 1, 8, "regs", 4), True, "kpm", True, True, True, True),
    # top-k alone on logits with the full log-probability: the row sum tree only for it, no fixed-point mass, no division
    ("f32", 4096, (128, 1, 4), True, "k", False, False, True, False),
]


@pytest.mark.L0
@pytest.mark.host_only(100)
@pytest.mark.parametrize("dtype,N,cfg,from_logits,fset,trow,idx,lp,lpk", IR_CASES, ids=lambda v: str(v))
def test_draw_support_ir_uses_only_declared_forms(tmp_path, dtype, N, cfg, from_logits, fset, trow, idx, lp, lpk):
    """Compile one kernel per code path, launching nothing, and check the PTX: `.rn` arithmetic only, `ex2.approx` iff
    logits and `lg2.approx` iff a log-probability is formed, the declared `cvt.rzi.s64.f32` iff top-p, a division only
    where one is declared (`div(2^44, S)` for top-p, the per-row temperature's), the shared-memory integer adds of the
    histograms, the cluster forms only in cluster members, `griddepcontrol` in every kernel (PDL is a runtime launch
    argument), no fast-math anywhere."""
    require_dsl()
    f = SETS[fset]
    code = (
        "from cudnn.sampling.batch_invariant.schedule import LSEConfig\n"
        "from cudnn.sampling.batch_invariant.draw_support_kernel import get_compiled_kernel\n"
        "from cudnn.sampling.batch_invariant.support_spec import Filters\n"
        f"compile_for_device(get_compiled_kernel, {dtype!r}, {N}, LSEConfig{cfg}, {from_logits}, "
        f"Filters({f.top_k!r}, {f.top_p!r}, {f.min_p!r}, {f.order!r}), {trow}, {idx}, {lp}, False, 'mass', {lpk})\n"
    )
    _, ptx = compile_device_free(tmp_path, code)
    bad = bad_ptx_ops(ptx)
    assert not bad, f"PTX contains non-admitted floating-point forms: {bad}"
    assert "ftz" not in ptx.replace("ex2.approx.ftz.f32", "").replace("lg2.approx.ftz.f32", "")
    assert ("ex2.approx.ftz.f32" in ptx) == from_logits
    assert ("lg2.approx.ftz.f32" in ptx) == (lp or lpk)
    assert ("cvt.rzi.s64.f32" in ptx) == (f.top_p is not None)
    assert ("div.rn.f32" in ptx) == (trow or f.top_p is not None)  # div(2^44, S) for top-p, LOG2E / T_row
    assert "griddepcontrol.wait" in ptx and "griddepcontrol.launch_dependents" in ptx
    assert "red.shared.add.u32" in ptx
    Cc = cfg[4] if len(cfg) > 4 else 1
    assert ("barrier.cluster" in ptx) == (Cc > 1) and ("ld.shared::cluster.b32" in ptx) == (Cc > 1)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_kept_log_probs_receipt():
    """``fingerprint("log_probs", ..., top_k= / top_p= / min_p= / filter_apply_order=)`` is the row class's receipt joined
    with the support class's for logits; the values move nothing, the filter set, the order and the temperature form do;
    without a filter it is the plain receipt."""
    plain = CL.fingerprint("log_probs", N=1000, dtype="bf16", temperature=False)
    sup = SS.spec_fingerprint(Filters(top_k=1, top_p=1.0), 1000, True, "bf16", False)
    joined = CL.fingerprint("log_probs", N=1000, dtype="bf16", temperature=False, top_k=40, top_p=0.9)
    assert joined == f"{plain}+{sup}"
    assert joined == CL.fingerprint("log_probs", N=1000, dtype="bf16", temperature=False, top_k=1, top_p=0.5)
    assert joined != CL.fingerprint("log_probs", N=1000, dtype="bf16", temperature=False, top_k=40)
    assert joined != CL.fingerprint(
        "log_probs",
        N=1000,
        dtype="bf16",
        temperature=False,
        top_k=40,
        top_p=0.9,
        filter_apply_order="joint",
    )
    assert joined != CL.fingerprint("log_probs", N=1000, dtype="bf16", temperature=True, top_k=40, top_p=0.9)
    assert "+" not in plain and plain == CL.log_probs_fingerprint(1000, "bf16", False)  # the unfiltered call's receipt
    # with one filter the order still enters the receipt, though the bytes are the same in both orders
    # (test_kept_log_probs_without_a_cut_equal_log_probs)
    one = CL.fingerprint("log_probs", N=1000, dtype="bf16", temperature=False, top_k=40)
    assert one != CL.fingerprint("log_probs", N=1000, dtype="bf16", temperature=False, top_k=40, filter_apply_order="joint")


# ------------------------------------------------------------------------------------------------ device
@pytest.mark.parametrize("dtype,N,sweep", _cells(NS, NS_L0))
def test_probs_match_exact_model_across_configs(sampling_device, dtype, N, sweep):
    """Token, validity and the kept mass equal the exact model bit for bit for every filter set of the vocabulary at the
    dispatcher's pick and (the member sweep) across single-CTA / cluster / staged / wide members (per-row parameters with
    the degenerate values among them)."""
    M = 12
    w = weights(M, N, dtype)
    s, o = keys(M)
    for fset in SETS_BY_N[N]:
        kw, filters = params(fset, M, N)
        ref = DR.draw_support_reference(w, s.tolist(), o.tolist(), filters)
        for cfg in (_configs(N, dtype.itemsize) if sweep else []) + [None]:
            r = probs_draw(w, s, o, config=cfg, **kw)
            _same(r, ref, label=f"{fset} {cfg.describe() if cfg else 'default'}")


@pytest.mark.parametrize("dtype,N,sweep", _cells(NS, NS_L0))
def test_logits_match_exact_model_and_logprob(sampling_device, dtype, N, sweep):
    """Logits with per-row temperatures and ties: token, validity, the kept mass and the drawn token's two
    log-probabilities (under the full distribution, under the kept set) equal the exact model bit for bit at the
    dispatcher's pick and across configs (the member sweep); the full one is ``log_probs_forward`` at the drawn token, bit
    for bit (R4)."""
    M = 12
    x = tied_logits(M, N, dtype, seed=4)
    s, o = keys(M, 3)
    temps = uniform_rows(M, 3, shift=0.5)
    for fset in SETS_BY_N[N]:
        kw, filters = params(fset, M, N, seed=1)
        ref = DR.draw_support_reference(x, s.tolist(), o.tolist(), filters, from_logits=True, temperature=temps)
        for cfg in (_configs(N, dtype.itemsize) if sweep else []) + [None]:
            r = logits_draw(
                x,
                s,
                o,
                temperature=temps,
                return_logprob=True,
                return_kept_logprob=True,
                config=cfg,
                **kw,
            )
            _same(
                r,
                ref,
                lp=True,
                lpk=True,
                label=f"{fset} {cfg.describe() if cfg else 'default'}",
            )
        ok = r["valid"]
        full = log_probs(x, r["samples"].clamp(min=0), temps)
        assert torch.equal(_bits(r["logp"][ok]), _bits(full[ok])), f"{fset}: the full-distribution log-probability is not log_probs at the token"


@pytest.mark.L0
def test_support_then_draw_and_the_public_entries(sampling_device):
    """The composition equals the support class's mask then the plain draw over the masked weights (token, validity
    and the kept mass bit for bit); the five public ops are the generic entry (scalars and per-row parameters, both
    orders); a drawn token is always kept; for logits the drawn token's log-probability is the support's renormalised
    one at the token (R4); the ``TupleDict`` keys follow the outputs requested; the error contract of the parameters."""
    N, M = 1000, 6
    w = weights(M, N, torch.float32)
    s, o = keys(M, 4)
    ks = torch.tensor([1, 5, 0, N, 50, 7], dtype=torch.int32, device="cuda")
    sup = support_reference(w, [Filters(top_k=int(k)) for k in ks.tolist()])
    wk = torch.where(sup["mask"].cuda(), w, torch.zeros_like(w))
    tok3, ok3 = cudnn.ops.sampling.from_probs_forward(wk, seed=s, offset=o, return_valid=True, batch_invariant=True)
    r = probs_draw(w, s, o, top_k=ks)
    assert torch.equal(r["samples"], tok3) and torch.equal(r["valid"], ok3)
    _same_nan(r["mass"], sup["mass"], "mass")
    assert not bool(r["valid"][2]) and int(r["samples"][2]) == -1  # k = 0 keeps nothing
    assert bool(r["valid"][0]) and bool(r["valid"][3])  # k = 1 / k = N draw
    assert not bool(r["valid"][5])  # the all-zero row
    res = sample("top_k_sampling_from_probs", w, ks, seed=s, offset=o, return_valid=True)
    assert list(res.keys()) == ["samples", "valid"]
    tk, vk = res
    assert torch.equal(tk, r["samples"]) and torch.equal(vk, r["valid"])
    tk = sample("top_k_sampling_from_probs", w, 7, seed=s, offset=o)["samples"]
    want = probs_draw(w, s, o, top_k=7)["samples"]
    assert torch.equal(tk, want)
    ps = torch.tensor([0.9, 0.5, 0.0, 1.0, 0.3, 0.99], device="cuda")
    tp = sample("top_p_sampling_from_probs", w, ps, seed=s, offset=o)["samples"]
    want = probs_draw(w, s, o, top_p=ps)["samples"]
    assert torch.equal(tp, want)
    tp = sample("top_p_sampling_from_probs", w, 0.8, seed=s, offset=o)["samples"]
    want = probs_draw(w, s, o, top_p=0.8)["samples"]
    assert torch.equal(tp, want)
    ms = uniform_rows(M, 4, scale=0.5)
    tm = sample("min_p_sampling_from_probs", w, ms, seed=s, offset=o)["samples"]
    want = probs_draw(w, s, o, min_p=ms)["samples"]
    assert torch.equal(tm, want)
    tm = sample("min_p_sampling_from_probs", w, 0.1, seed=s, offset=o)["samples"]
    want = probs_draw(w, s, o, min_p=0.1)["samples"]
    assert torch.equal(tm, want)
    for order in ("top_k_first", "joint"):
        r2 = probs_draw(w, s, o, top_k=ks, top_p=ps, order=order)
        t2 = sample("top_k_top_p_sampling_from_probs", w, ks, ps, filter_apply_order=order, seed=s, offset=o)["samples"]
        assert torch.equal(t2, r2["samples"])
        sup2 = support_reference(
            w,
            [Filters(top_k=int(k), top_p=float(pp), order=order) for k, pp in zip(ks.tolist(), ps.tolist(), strict=False)],
        )
        _same_nan(r2["mass"], sup2["mass"], "mass")
        for i in range(M):
            if bool(r2["valid"][i]):
                assert bool(sup2["mask"][i, int(r2["samples"][i])])
    # logits: the kept log-probability is the support's renormalised one at the token and the full one is log_probs
    # there (R4); the public op returns samples[, logp][, kept_logp] and takes the temperature the classes take
    x = tied_logits(M, N, torch.bfloat16, seed=2)
    temps = uniform_rows(M, 2, shift=0.5)
    op = "top_k_top_p_sampling_from_logits"
    for order in ("top_k_first", "joint"):
        rl = logits_draw(
            x,
            s,
            o,
            top_k=ks,
            top_p=ps,
            order=order,
            return_logprob=True,
            return_kept_logprob=True,
        )
        res = sample(op, x, ks, ps, filter_apply_order=order, seed=s, offset=o)
        assert list(res.keys()) == ["samples"] and torch.equal(res["samples"], rl["samples"])
        res = sample(op, x, ks, ps, filter_apply_order=order, seed=s, offset=o, return_logprob=True, return_kept_logprob=True)
        assert list(res.keys()) == ["samples", "logp", "kept_logp"]
        tk, lpf, lpk = res
        assert torch.equal(tk, rl["samples"])
        _same_nan(lpf, rl["logp"], "public logp")
        _same_nan(lpk, rl["kept_logp"], "public kept_logp")
        res = sample(op, x, ks, ps, filter_apply_order=order, seed=s, offset=o, return_kept_logprob=True)
        assert list(res.keys()) == ["samples", "kept_logp"]
        tk2, lpk2 = res
        assert torch.equal(tk2, rl["samples"])
        _same_nan(lpk2, rl["kept_logp"], "op kept_logp")
        rt = logits_draw(x, s, o, top_k=ks, top_p=ps, order=order, temperature=temps)
        tt = sample(op, x, ks, ps, filter_apply_order=order, seed=s, offset=o, temperature=temps)["samples"]
        assert torch.equal(tt, rt["samples"])
        supl = support_reference(
            x,
            [Filters(top_k=int(k), top_p=float(pp), order=order) for k, pp in zip(ks.tolist(), ps.tolist(), strict=False)],
            from_logits=True,
        )
        _same_nan(rl["mass"], supl["mass"], "mass")
        full = log_probs(x, rl["samples"].clamp(min=0))
        for i in range(M):
            if bool(rl["valid"][i]):
                t = int(rl["samples"][i])
                assert bool(supl["mask"][i, t])
                assert rl["kept_logp"][i].view(torch.int32).item() == (supl["logprobs"][i, t].view(torch.int32).item())
                assert rl["logp"][i].view(torch.int32).item() == (full[i].view(torch.int32).item())
            else:
                assert bool(torch.isnan(rl["logp"][i])) and bool(torch.isnan(rl["kept_logp"][i]))
    with pytest.raises(ValueError, match="at least one"):
        probs_draw(w, s, o)
    with pytest.raises(ValueError, match="log-probability"):
        probs_draw(w, s, o, top_k=5, return_logprob=True)
    with pytest.raises(ValueError, match="log-probability"):
        probs_draw(w, s, o, top_k=5, return_kept_logprob=True)
    with pytest.raises(ValueError, match="Invalid filter_apply_order"):
        sample("top_k_top_p_sampling_from_probs", w, 5, 0.9, filter_apply_order="p_first", seed=s, offset=o)
    with pytest.raises(ValueError, match="top_k"):
        probs_draw(w, s, o, top_k=torch.ones(5, dtype=torch.int32, device="cuda"))
    with pytest.raises(ValueError, match="one row per CTA"):
        probs_draw(w, s, o, top_k=5, config=C.LSEConfig(32, 4, 4))


@pytest.mark.L0
def test_index_gather_and_batch_invariance(sampling_device):
    """``indices[i]`` selects the source row of output ``i`` (the output takes the indices' dtype on the public ops; an
    index outside the source rows makes its output invalid); logits with the log-probability through the gather. R2:
    rows alone equal their rows in the batch, a permuted batch permutes the tokens, sub-batches agree."""
    N = 1000
    w = weights(8, N, torch.float32, seed=2)
    idx = torch.tensor([3, 0, 0, 7, 1, 3], device="cuda")
    s, o = keys(6, 7)
    # a per-row filter tensor is one entry per SOURCE row under indices (the operator's rule): 8 entries for the 8 rows
    # of w, output i reading indices[i]'s
    ks = torch.tensor([2, 9, 9, 4, 1, 2, 7, 3], dtype=torch.int32, device="cuda")
    ps = torch.tensor([0.5, 0.9, 0.9, 0.7, 1.0, 0.5, 0.8, 0.6], device="cuda")
    filters = [Filters(top_k=int(ks[idx[i]]), top_p=float(ps[idx[i]])) for i in range(6)]
    r = probs_draw(w, s, o, top_k=ks, top_p=ps, indices=idx)
    ref = DR.draw_support_reference(w[idx].cpu(), s.tolist(), o.tolist(), filters)
    _same(r, ref)
    assert bool(r["valid"].all())
    t32 = sample("top_k_top_p_sampling_from_probs", w, ks, ps, indices=idx.to(torch.int32), seed=s, offset=o)["samples"]
    assert t32.dtype == torch.int32 and torch.equal(t32, r["samples"])
    t64 = sample("top_k_top_p_sampling_from_probs", w, ks, ps, indices=idx, seed=s, offset=o)["samples"]
    assert t64.dtype == torch.int64 and torch.equal(t64, r["samples"].long())
    bad = idx.clone()
    bad[4] = 99
    rb = probs_draw(w, s, o, top_k=ks, top_p=ps, indices=bad)
    assert not bool(rb["valid"][4]) and int(rb["samples"][4]) == -1
    assert torch.equal(rb["samples"][:4], r["samples"][:4])
    with pytest.raises(ValueError, match="source row"):  # a per-output tensor is not the operator's rule
        probs_draw(w, s, o, top_k=ks[:6], top_p=ps[:6], indices=idx)
    one = probs_draw(w, s, o, top_k=torch.tensor([3], device="cuda"), top_p=0.9, indices=idx)
    scalar = probs_draw(w, s, o, top_k=3, top_p=0.9, indices=idx)
    assert torch.equal(one["samples"], scalar["samples"])  # a one-value tensor broadcasts
    x = tied_logits(8, N, torch.float32, seed=3)
    rl = logits_draw(x, s, o, top_k=ks, top_p=ps, indices=idx, return_logprob=True)
    refl = DR.draw_support_reference(x[idx].cpu(), s.tolist(), o.tolist(), filters, from_logits=True)
    _same(rl, refl, lp=True)
    # R2
    N, M = 4096, 64
    w = weights(M, N, torch.float32, seed=5)
    s, o = keys(M, 9)
    kw, _ = params("kpm", M, N, seed=2)
    full = probs_draw(w, s, o, **kw)["samples"]

    def sub(sel):
        return probs_draw(
            w[sel].contiguous(),
            s[sel],
            o[sel],
            top_k=kw["top_k"][sel],
            top_p=kw["top_p"][sel],
            min_p=kw["min_p"][sel],
            order=kw["order"],
        )["samples"]

    for i in (0, 17, 63):
        got = sub(slice(i, i + 1))
        assert torch.equal(got, full[i : i + 1])
    perm = torch.randperm(M, generator=torch.Generator().manual_seed(1)).cuda()
    got = sub(perm)
    assert torch.equal(got, full[perm])
    for k in (3, 8, 16):
        sel = torch.randperm(M, generator=torch.Generator().manual_seed(k))[:k].cuda()
        got = sub(sel)
        assert torch.equal(got, full[sel]), k


@pytest.mark.L0
def test_batch_invariance_the_way_the_operator_was_probed(sampling_device):
    """The probe that found the operator's own samplers slot-dependent, run on the flag for every op: row 5's token alone
    == at slot 5 of a batch of 64 == at slot 5 of a batch of 8 (same per-row seed / offset); a batch permutation moves no
    token."""
    g = torch.Generator().manual_seed(0)
    N, M = 32000, 64
    probs = torch.softmax(torch.randn(M, N, generator=g) * 2, dim=-1).cuda()
    lg = (torch.randn(M, N, generator=g) * 2).cuda()
    seed = torch.full((M,), 1234, dtype=torch.int64, device="cuda")
    off = torch.full((M,), 7, dtype=torch.int64, device="cuda")
    perm = torch.roll(torch.arange(M, device="cuda"), 1)
    for op, x, args in (
        ("top_k_sampling_from_probs", probs, (40,)),
        ("top_p_sampling_from_probs", probs, (0.9,)),
        ("min_p_sampling_from_probs", probs, (0.05,)),
        ("top_k_top_p_sampling_from_probs", probs, (40, 0.9)),
        ("top_k_top_p_sampling_from_logits", lg, (40, 0.9)),
    ):
        a = sample(op, x, *args, seed=seed, offset=off)["samples"]
        again = sample(op, x, *args, seed=seed, offset=off)["samples"]
        assert torch.equal(a, again), op
        alone = sample(op, x[5:6].clone(), *args, seed=seed[:1], offset=off[:1])["samples"]
        a8 = sample(op, x[:8], *args, seed=seed[:8], offset=off[:8])["samples"]
        assert int(alone[0]) == int(a[5]) == int(a8[5]), op
        ap = sample(op, x[perm], *args, seed=seed[perm], offset=off[perm])["samples"]
        assert torch.equal(ap, a[perm]), f"{op}: a batch permutation moved a token"


@pytest.mark.L0
def test_generator_only_call_shape_and_key_forms(sampling_device):
    """One output row: a call with only a ``generator`` reserves ``(seed, offset)`` exactly as the operator's path does
    (32 per row for the rejection samplers, one for min-p), so a fresh generator seeded alike reproduces the draw through
    the exact model; a scalar key and a length-one tensor are that row's key; a seed without an offset takes the
    generator's pair; uint64 keys are read by their bits. Several rows need one key per output row: a shared key is
    refused without advancing the generator; per-row tensors are the caller's. A refused filter value does not advance
    the generator either: the filters are checked before the key is reserved. A Python key that is not an int of the
    key's 64 bits (a str, a float, a bool, an int outside ``[-2^63, 2^64)``) is refused."""
    from cudnn.sampling.batch_invariant._keys import get_seed_and_offset

    N, M = 1000, 6
    p = weights(M, N, torch.float32, seed=4)
    x = tied_logits(M, N, torch.bfloat16)
    dev = torch.device("cuda", torch.cuda.current_device())
    for op, inp, args, f, inc, fl in (
        ("top_k_sampling_from_probs", p, (5,), Filters(top_k=5), 32, False),
        ("top_p_sampling_from_probs", p, (0.7,), Filters(top_p=0.7), 32, False),
        ("min_p_sampling_from_probs", p, (0.1,), Filters(min_p=0.1), 1, False),
        ("top_k_top_p_sampling_from_probs", p, (5, 0.7), Filters(top_k=5, top_p=0.7), 32, False),
        ("top_k_top_p_sampling_from_logits", x, (5, 0.7), Filters(top_k=5, top_p=0.7), 32, True),
    ):
        one = inp[1:2].clone()
        g = torch.Generator(device="cuda").manual_seed(11)
        tok = sample(op, one, *args, generator=g)["samples"]
        g2 = torch.Generator(device="cuda").manual_seed(11)
        seed, offset = get_seed_and_offset(inc, g2, dev)
        ref = DR.draw_support_reference(one, [seed], [offset], [f], from_logits=fl)
        assert torch.equal(tok.cpu().long(), ref["samples"]) and bool(ref["valid"].all()), op
        got = sample(op, one, *args, seed=seed, offset=offset)["samples"]
        assert torch.equal(got, tok), op
        got = sample(
            op,
            one,
            *args,
            seed=torch.tensor([seed], device="cuda"),
            offset=torch.tensor([offset], device="cuda"),
        )["samples"]
        assert torch.equal(got, tok), op
        g3 = torch.Generator(device="cuda").manual_seed(11)
        got = sample(op, one, *args, seed=5, generator=g3)["samples"]
        assert torch.equal(got, tok), op
        g_bad = torch.Generator(device="cuda").manual_seed(1)
        state = g_bad.get_state()
        for kw in (
            dict(generator=g_bad),
            dict(seed=3, offset=4),
            dict(
                seed=torch.tensor([3], device="cuda"),
                offset=torch.tensor([4], device="cuda"),
            ),
        ):
            with pytest.raises(ValueError, match="one key per output row"):
                sample(op, inp, *args, **kw)
        assert torch.equal(g_bad.get_state(), state), "a refused call must not advance the generator"
        with pytest.raises(ValueError, match="generator"):  # a CPU generator reserves no CUDA key: refused before it is read
            sample(op, one, *args, generator=torch.Generator().manual_seed(1))
        for k in ("5", 5.9, True, 2**64 + 5, -(2**64) + 5):  # a Python key is an int in [-2^63, 2^64), never int(k)
            with pytest.raises(ValueError, match="seed"):
                sample(op, one, *args, seed=k, offset=7)
            with pytest.raises(ValueError, match="offset"):
                sample(op, one, *args, seed=5, offset=k)
        s = torch.full((M,), 3, dtype=torch.int64, device="cuda")
        o = torch.arange(M, device="cuda")
        got = sample(op, inp, *args, seed=s, offset=o)["samples"]
        ref = DR.draw_support_reference(inp, s.tolist(), o.tolist(), [f] * M, from_logits=fl)
        assert torch.equal(got.cpu().long(), ref["samples"]), op
    g = torch.Generator(device="cuda").manual_seed(1)
    state = g.get_state()
    for op, inp, args in (
        ("top_p_sampling_from_probs", p, (1e39,)),  # rounds to infinity in FP32
        ("min_p_sampling_from_probs", p, (-0.5,)),
        ("top_k_sampling_from_probs", p, (2**40,)),
        ("top_k_top_p_sampling_from_logits", x, (5, 1e39)),
    ):
        with pytest.raises(ValueError, match="top_|min_p"):
            sample(op, inp[1:2].clone(), *args, generator=g)
    assert torch.equal(g.get_state(), state), "a refused filter must not advance the generator"
    big = 2**63 + 5
    su = torch.full((M,), big, dtype=torch.uint64, device="cuda")
    ou = torch.full((M,), 2**64 - 3, dtype=torch.uint64, device="cuda")
    tok = sample("top_k_sampling_from_probs", p, 5, seed=su, offset=ou)["samples"]
    ref = DR.draw_support_reference(p, [big] * M, [2**64 - 3] * M, [Filters(top_k=5)] * M)
    assert torch.equal(tok.cpu().long(), ref["samples"])
    with pytest.raises(ValueError, match="length"):
        sample("top_k_sampling_from_probs", p, 5, seed=torch.zeros(5, dtype=torch.int64, device="cuda"), offset=ou)
    with pytest.raises(ValueError, match="both"):
        sample("top_k_sampling_from_probs", p, 5, seed=su, offset=3)


@pytest.mark.L0
def test_degenerate_parameters_and_invalid_rows(sampling_device):
    """``k <= 0`` keeps nothing (invalid), ``k >= N`` everything (the plain draw); ``p >= 1`` every positive weight (the
    plain draw); ``min_p = 1`` the maximum (ties), ``min_p > 1`` nothing, ``min_p = 0`` every positive weight; an all-zero
    row and a row with an infinite weight are invalid; every case the exact model's; ``return_valid`` reports them; a
    Python filter value outside its documented form (a str, a bool, out of range, beyond the float range) raises."""
    from cudnn.sampling.batch_invariant._support import BatchInvariantUnsupportedError

    def plain_draw(rows, s_, o_):
        return cudnn.ops.sampling.from_probs_forward(rows, seed=s_, offset=o_, batch_invariant=True)["samples"]

    N, M = 1000, 10
    w = weights(M, N, torch.float32, seed=6)
    w[6] = 0.0
    w[6, 10] = float("inf")
    w[8] = w[8] * 2.0**-100  # a tiny-sum row: the fixed-point scale overflows under top-p (nothing kept, invalid)
    w[9, 3] = float("nan")  # a NaN weight: the row is invalid under every filter
    s, o = keys(M, 5)
    ks = torch.tensor([0, -3, N, 2 * N, 1, 5, 5, 5, 5, 5], dtype=torch.int32, device="cuda")
    r = probs_draw(w, s, o, top_k=ks)
    _same(
        r,
        DR.draw_support_reference(w, s.tolist(), o.tolist(), [Filters(top_k=int(k)) for k in ks]),
    )
    want = torch.tensor([0, 0, 1, 1, 1, 0, 0, 1, 1, 0], dtype=torch.bool, device="cuda")
    assert torch.equal(r["valid"], want)
    plain = plain_draw(w[2:4], s[2:4], o[2:4])
    assert torch.equal(r["samples"][2:4], plain)
    assert int(r["samples"][4]) == int(w[4].argmax())
    assert int(r["samples"][7]) == 11  # the one-hot row
    tk, vk = sample("top_k_sampling_from_probs", w, ks, seed=s, offset=o, return_valid=True)
    assert torch.equal(vk, want) and torch.equal(tk, r["samples"])
    # an int64 top_k past the int32 range never wraps: clamped to [0, N] before the cast (>= N everything, <= 0 nothing)
    ks64 = torch.tensor(
        [2**31 + 3, 2**32 + 40, -5, N, 2**40, 0, 5, 5, 5, 5],
        dtype=torch.int64,
        device="cuda",
    )
    r64 = probs_draw(w, s, o, top_k=ks64)
    _same(
        r64,
        DR.draw_support_reference(w, s.tolist(), o.tolist(), [Filters(top_k=int(k)) for k in ks64.tolist()]),
    )
    plain = plain_draw(w[:2], s[:2], o[:2])
    assert torch.equal(r64["samples"][:2], plain)
    assert not bool(r64["valid"][2]) and not bool(r64["valid"][5])
    ps = torch.tensor([0.0, 1.0, 1.5, 0.5, 0.999, 0.5, 0.5, 1e-9, 0.5, 0.5], device="cuda")
    r = probs_draw(w, s, o, top_p=ps)
    _same(
        r,
        DR.draw_support_reference(w, s.tolist(), o.tolist(), [Filters(top_p=float(p)) for p in ps]),
    )
    plain = plain_draw(w[1:3], s[1:3], o[1:3])
    assert torch.equal(r["samples"][1:3], plain)
    assert not bool(r["valid"][5]) and not bool(r["valid"][6])
    assert not bool(r["valid"][8]) and not bool(r["valid"][9])  # the tiny-sum row under top-p, the NaN row
    ms = torch.tensor([0.0, 1.0, 1.5, 0.3, 0.0, 0.0, 0.0, 0.5, 0.1, 0.5], device="cuda")
    r = probs_draw(w, s, o, min_p=ms)
    _same(
        r,
        DR.draw_support_reference(w, s.tolist(), o.tolist(), [Filters(min_p=float(m)) for m in ms]),
    )
    assert int(r["samples"][1]) == int(w[1].argmax())  # min_p = 1: the maximum alone
    assert not bool(r["valid"][2])  # min_p > 1 keeps nothing
    plain = plain_draw(w[0:1], s[:1], o[:1])
    assert torch.equal(r["samples"][0:1], plain)
    assert not bool(r["valid"][5]) and not bool(r["valid"][6])
    assert bool(r["valid"][8]) and not bool(r["valid"][9])  # min-p has no fixed-point scale: the tiny row is valid
    # a Python filter value the class does not read as documented raises ValueError naming the filter, as a temperature
    # does: a str or a bool (int() / float() would take "5" or True), a value outside its range, a non-finite top_k, an
    # integer beyond the float range, a top_p / min_p that is finite in FP64 but rounds to infinity in FP32 (the precision
    # the kernel compares in)
    x = tied_logits(M, N, torch.bfloat16)
    ids = x.float().argmax(dim=1)
    for name, values in (
        ("top_k", ("5", True, 2**31, float("inf"), float("nan"))),
        ("top_p", ("0.5", False, -0.5, float("nan"), float("inf"), 10**400, 1e39, 3.4028235677973366e38)),
        ("min_p", ("0.1", True, -1.0, float("inf"), 10**400, 1e39)),
    ):
        for v in values:
            with pytest.raises(ValueError, match=name):
                sample(f"{name}_sampling_from_probs", w, v, seed=s, offset=o)
            with pytest.raises(ValueError, match=name):
                log_probs(x, ids, None, **{name: v})
    for op, inp in (("top_k_top_p_sampling_from_probs", w), ("top_k_top_p_sampling_from_logits", x)):
        with pytest.raises(ValueError, match="FP32"):
            sample(op, inp, 5, 1e39, seed=s, offset=o)
    big = 3.4028234663852886e38  # FP32's largest finite number: served, and like any p >= 1 it keeps every positive weight
    plain = sample("top_p_sampling_from_probs", w, 1.0, seed=s, offset=o)["samples"]
    assert torch.equal(sample("top_p_sampling_from_probs", w, big, seed=s, offset=o)["samples"], plain)
    # no configuration stages a 4 MB fp32 row within the budget at a cluster of 16: refused, never an assertion
    with pytest.raises(BatchInvariantUnsupportedError):
        sample(
            "top_k_sampling_from_probs",
            torch.rand(1, 1 << 20, device="cuda"),
            5,
            seed=s[:1],
            offset=o[:1],
        )


@pytest.mark.L0
def test_distribution_follows_the_kept_set(sampling_device):
    """4096 draws of one row (distinct offsets) never leave the kept set and their frequencies match the kept set's
    renormalisation ``p_j / mass`` within sampling error."""
    N, M = 1000, 4096
    row = weights(1, N, torch.float32, seed=7)[0]
    w = row.repeat(M, 1).contiguous()
    s = torch.full((M,), 12345, dtype=torch.int64, device="cuda")
    o = torch.arange(M, device="cuda", dtype=torch.int64)
    sup = support_reference(w[:1], [Filters(top_k=5, top_p=0.9)])
    kept = sup["mask"][0].cuda()
    p = torch.where(kept, row, torch.zeros_like(row))
    p = (p / p.sum()).cpu()
    tok = sample("top_k_top_p_sampling_from_probs", w, 5, 0.9, seed=s, offset=o)["samples"].cpu()
    assert bool(kept.cpu()[tok.long()].all())
    freq = torch.bincount(tok.long(), minlength=N).float() / M
    tol = 4 * torch.sqrt(p * (1 - p) / M) + 1e-3
    assert bool(((freq - p).abs() <= tol).all())
    assert len(set(tok.tolist())) >= 2


@pytest.mark.L1
def test_big_vocabulary(sampling_device):
    """152064 (Qwen's vocabulary) in bf16 logits under all three filters with per-row temperatures: the model's bits
    across two members and the dispatcher's pick."""
    M, N = 2, N_BIG
    x = tied_logits(M, N, torch.bfloat16, seed=1)
    s, o = keys(M, 2)
    temps = uniform_rows(M, 2, shift=0.5)
    kw, filters = params("kpm", M, N, seed=3)
    ref = DR.draw_support_reference(x, s.tolist(), o.tolist(), filters, from_logits=True, temperature=temps)
    for cfg in _configs(N, 2, 2) + [None]:
        r = logits_draw(x, s, o, temperature=temps, return_logprob=True, config=cfg, **kw)
        _same(r, ref, lp=True, label=cfg.describe() if cfg else "default")


def _ef_cases(M, g):
    ks = torch.randint(1, 200, (M,), generator=g).to(torch.int32).cuda()
    ps = torch.rand(M, generator=g).cuda()
    return [
        dict(top_k=1),
        dict(top_k=50),
        dict(top_p=0.0),
        dict(top_p=0.9),
        dict(top_k=50, top_p=0.9),
        dict(top_k=50, top_p=0.9, order="joint"),
        dict(top_k=50, top_p=0.9, min_p=0.05),
        dict(top_k=ks, top_p=ps),
    ]


def _ef_rows(M, N, g):
    """Random logits (the early finish runs), eight tie levels and two levels with 100 at the top (the four-pass tail
    runs), half the weights absent."""
    rows = [
        torch.randn(M, N, generator=g) * 2,
        torch.randint(0, 8, (M, N), generator=g).float() * 1.5,
    ]
    two = torch.zeros(M, N)
    two.scatter_(1, torch.rand(M, N, generator=g).argsort(dim=-1)[:, :100], 6.0)
    rows.append(two)
    sparse = torch.randn(M, N, generator=g) * 2
    sparse[torch.rand(M, N, generator=g) < 0.5] = float("-inf")
    rows.append(sparse)
    return rows


def _same_outputs(a, b, label):
    assert a.keys() == b.keys(), label
    for key in a.keys():
        if a[key].dtype.is_floating_point:
            _same_nan(a[key], b[key], f"{label} {key}")
        else:
            assert torch.equal(a[key], b[key]), f"{label} {key}"


@pytest.mark.L1
def test_early_finish_and_list_mode_are_placements(sampling_device):
    """The selection's placements give the same bits on every output (token, validity, mass, the two log-probabilities):
    the early finish -- after two passes, the compaction of the selected bin's candidates and the exact rank selection
    over them in place of the last two passes when they fit the list -- on the mass selection (the default), on both
    selections and off, and the count selection's list mode forced on and off against the kernel's rule. Rows whose cuts
    fall in small bins (random logits: the early finish runs), in large tie groups (eight levels; two levels with 100 at
    the top: the four-pass tail runs) and with half the weights absent; top-k / top-p / both orders / with min-p, per-row
    parameters, probabilities and logits, both dtypes, the dispatcher's pick."""
    sm = C.device_sm_count(torch.device("cuda"))
    g = torch.Generator().manual_seed(7)
    M = EF_M
    s, o = keys(M, 9)
    n_checked = 0
    for dtype in DT:
        eb = dtype.itemsize
        for N in EF_NS:
            cfg = DS.support_config(N, M, eb, sm)
            cases = _ef_cases(M, g)
            for lg_cpu in _ef_rows(M, N, g):
                lg = lg_cpu.to(dtype).cuda()
                probs = torch.nan_to_num(torch.softmax(lg.float(), dim=-1), nan=0.0).to(dtype)
                for from_logits in (False, True):
                    x = lg if from_logits else probs
                    f = logits_draw if from_logits else probs_draw
                    for case in cases:
                        kw = dict(
                            case,
                            config=cfg,
                            return_logprob=from_logits,
                            return_kept_logprob=from_logits,
                        )
                        ref = f(x, s, o, early_finish="", **kw)
                        label = (
                            dtype,
                            N,
                            from_logits,
                            {k: v for k, v in case.items() if not torch.is_tensor(v)},
                        )
                        _same_outputs(f(x, s, o, early_finish="all", **kw), ref, label)
                        _same_outputs(f(x, s, o, **kw), ref, label)
                        _same_outputs(f(x, s, o, count_list=False, **kw), ref, label)
                        _same_outputs(f(x, s, o, count_list=True, **kw), ref, label)
                        n_checked += 1
    assert n_checked == len(DT) * len(EF_NS) * 4 * 2 * 8


@pytest.mark.L0
def test_sm_count_independence(sampling_device):
    """Where the SM counts split the live dispatcher's pick (a cell of ``SM_SPLIT_GRID``; skipped when none does) the
    tokens and the kept mass are the same bits."""
    for N, M in sm_split_cells(DS.support_config, 2, *SM_SPLIT_GRID):
        w = weights(M, N, torch.bfloat16, seed=3)
        s, o = keys(M, 6)
        kw, _ = params("kp", M, N, seed=4)
        outs = [probs_draw(w, s, o, sm_count=sm, **kw) for sm in SM_COUNTS]
        for r in outs[1:]:
            assert torch.equal(r["samples"], outs[0]["samples"])
            assert torch.equal(r["mass"], outs[0]["mass"])


@pytest.mark.L0
def test_determinism_graph_replay_and_pdl(sampling_device):
    """R1: repeated launches, PDL off and on, and CUDA-graph replay give the same tokens; the captured launches
    synchronise nothing with the host."""
    from cudnn.sampling.batch_invariant.draw_support_api import draw_support

    N, M = 4096, 5
    p = weights(M, N, torch.bfloat16)
    x = tied_logits(M, N, torch.bfloat16)
    s, o = keys(M, 7)

    def fk():
        return sample("top_k_sampling_from_probs", p, 7, seed=s, offset=o)["samples"]

    def fx():
        return sample("top_k_top_p_sampling_from_logits", x, 7, 0.8, seed=s, offset=o)["samples"]

    ref_p, ref_x = fk(), fx()
    for _ in range(3):
        got_p, got_x = fk(), fx()
        assert torch.equal(got_p, ref_p) and torch.equal(got_x, ref_x)
    for pdl in (False, True):
        got_p = draw_support(p, s, o, top_k=7, enable_pdl=pdl)["samples"]
        got_x = draw_support(x, s, o, from_logits=True, top_k=7, top_p=0.8, enable_pdl=pdl)["samples"]
        assert torch.equal(got_p, ref_p) and torch.equal(got_x, ref_x), pdl
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(st):
            fk()
            fx()
            torch.cuda.current_stream().synchronize()
            with torch.cuda.graph(g, stream=st):
                mode = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    tp, tx = fk(), fx()
                finally:
                    torch.cuda.set_sync_debug_mode(mode)
        torch.cuda.synchronize()
        tp.fill_(-7)
        tx.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(tp, ref_p) and torch.equal(tx, ref_x)
    finally:
        g.reset()


@pytest.mark.L0
def test_scalar_filter_cache_is_ordered_across_streams(sampling_device):
    """The per-row tensor of a Python-scalar filter is cached on its first use; a call on ANOTHER stream must not read it
    before the creating stream's fill has run (with the fill queued behind busy work on the creating stream). The entry
    orders other streams after its fill, device side. The (value, rows) pair is this test's own, so its first use is
    here."""
    N, M, k = 1000, 601, 43
    p = weights(M, N, torch.bfloat16)
    s, o = keys(M, 11)
    k_rows = torch.full((M,), k, dtype=torch.int32, device="cuda")  # a per-row tensor: no cache involved
    ref = sample("top_k_sampling_from_probs", p, k_rows, seed=s, offset=o)["samples"]
    torch.cuda.synchronize()
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    a.wait_stream(torch.cuda.current_stream())
    b.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(a):
        busy = torch.randn(8192, 8192, device="cuda")
        for _ in range(4):  # tens of milliseconds: the scalar's fill queues behind it on this stream
            busy = busy @ busy / 128.0
        out_a = sample("top_k_sampling_from_probs", p, k, seed=s, offset=o)["samples"]
    with torch.cuda.stream(b):  # the cached tensor, before the fill on stream a has run
        out_b = sample("top_k_sampling_from_probs", p, k, seed=s, offset=o)["samples"]
    torch.cuda.synchronize()
    assert torch.equal(out_a, ref)
    assert torch.equal(out_b, ref), f"{int((out_b != ref).sum())} of {M} rows read the scalar filter before its fill"
    del busy


@pytest.mark.L0
def test_scalar_filter_rows_are_kept_least_recently_used(sampling_device):
    """The per-row tensor of a Python-scalar filter is filled once per (device, dtype, value, rows) and kept while it is
    among the most recently used: a steady workload of 300 row counts (more tensors than a cache that stops at 256 entries
    keeps) allocates nothing once warm, and the cache stays bounded."""
    from cudnn.sampling.batch_invariant import draw_support_api as DSA

    dev = torch.device("cuda", torch.cuda.current_device())
    value = 0.4375  # this test's own value (exact in FP32)
    for M in range(1, 301):
        t, _ = DSA._row_param(value, M, (M,), dev, torch.float32, "top_p")
        assert torch.equal(t, torch.full((M,), value, device=dev))
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    for _ in range(2):
        for M in range(1, 301):
            DSA._row_param(value, M, (M,), dev, torch.float32, "top_p")
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations, "a steady workload allocated"
    info = DSA._scalar_rows.cache_info()
    assert info.currsize <= info.maxsize


@pytest.mark.L0
def test_scalar_filter_rows_evicted_under_another_streams_read(sampling_device):
    """A cached per-row tensor read on a stream other than the one that filled it records that stream, so its block is
    not reused under the read once the cache evicts it: a side stream reads the tensor behind a long sleep while the
    current stream evicts it (``maxsize`` other values) and allocates blocks of its size until it gets the tensor's own
    block back -- which, without the record, it does at once -- and the side stream's read still sees the value."""
    from cudnn.sampling.batch_invariant import draw_support_api as DSA

    if not hasattr(torch.cuda, "_sleep"):
        pytest.skip("torch.cuda._sleep is unavailable")
    dev = torch.device("cuda", torch.cuda.current_device())
    value, M = 0.3125, 7  # this test's own value

    def rows(v):
        return DSA._row_param(v, M, (M,), dev, torch.float32, "top_p")[0]

    rows(value)  # filled on the current stream
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        torch.cuda._sleep(2_000_000_000)  # park the side stream: its read below runs after the eviction
        t = rows(value)  # a hit, on another stream than the filling one
        copy = t.clone()
    ptr = t.data_ptr()
    del t
    for i in range(DSA._scalar_rows.cache_info().maxsize):  # evicts every older entry, this test's tensor included
        rows(1.0 + i * 2.0**-12)
    blocks = []
    for _ in range(4096):  # the allocator hands out free blocks of this size in address order
        blocks.append(torch.zeros(M, device=dev))
        if blocks[-1].data_ptr() == ptr:
            break
    if side.query():
        pytest.skip("the side stream finished before the eviction (a slow host): the race was not exercised")
    torch.cuda.synchronize()
    assert torch.equal(copy, torch.full((M,), value, device=dev)), "an evicted tensor's block was reused under another stream's read"


@pytest.mark.L0
def test_preallocated_outputs(sampling_device):
    """Caller-owned output buffers on the public ops (``out=`` on every truncated sampler; ``logprob_out=`` /
    ``kept_logprob_out=`` on the logits one, implying their ``return_*``): written in place and returned as given, bit
    for bit the allocating call; the contract (dtype, shape) refused rather than copied; a log-probability buffer on
    weights refused; an output overlapping an input, a parameter or another output refused, the inputs as passed (also
    where the call converts them first)."""
    N, M = 1000, 6
    w = weights(M, N, torch.float32)
    s, o = keys(M, 4)
    ks = torch.tensor([1, 5, 0, N, 50, 7], dtype=torch.int32, device="cuda")
    ref = sample("top_k_sampling_from_probs", w, ks, seed=s, offset=o)["samples"]
    ob = torch.empty(M, dtype=torch.int32, device="cuda")
    r = sample("top_k_sampling_from_probs", w, ks, seed=s, offset=o, out=ob)["samples"]
    assert r is ob and torch.equal(ob, ref)
    r2, v2 = sample("top_k_sampling_from_probs", w, ks, seed=s, offset=o, return_valid=True, out=ob)
    assert r2 is ob and v2.dtype == torch.bool and torch.equal(ob, ref)
    ps = torch.tensor([0.9, 0.5, 0.0, 1.0, 0.3, 0.99], device="cuda")
    x = tied_logits(M, N, torch.bfloat16, seed=2)
    op = "top_k_top_p_sampling_from_logits"
    ref_t, ref_lp, ref_lpk = sample(op, x, ks, ps, seed=s, offset=o, return_logprob=True, return_kept_logprob=True)
    tb = torch.empty(M, dtype=torch.int32, device="cuda")
    lb = torch.empty(M, dtype=torch.float32, device="cuda")
    kb = torch.empty(M, dtype=torch.float32, device="cuda")
    t2, l2, k2 = sample(op, x, ks, ps, seed=s, offset=o, out=tb, logprob_out=lb, kept_logprob_out=kb)
    assert t2 is tb and l2 is lb and k2 is kb and torch.equal(tb, ref_t)
    _same_nan(lb, ref_lp, "logprob_out")
    _same_nan(kb, ref_lpk, "kept_logprob_out")
    # the contract: refused, never copied; a log-probability buffer on weights
    with pytest.raises(ValueError, match="dtype"):
        sample("top_k_sampling_from_probs", w, ks, seed=s, offset=o, out=lb)
    with pytest.raises(ValueError, match="shape"):
        sample(op, x, ks, ps, seed=s, offset=o, out=torch.empty(M + 1, dtype=torch.int32, device="cuda"))
    with pytest.raises(ValueError, match="log-probability"):
        probs_draw(w, s, o, top_k=5, logprob_out=lb)
    # overlap: an output may not overlap the input's storage, nor another output (a dtype view included)
    with pytest.raises(ValueError, match="overlap"):
        sample(op, x, ks, ps, seed=s, offset=o, out=x.view(-1)[: 2 * M].view(torch.int32))
    with pytest.raises(ValueError, match="overlap"):
        sample(op, x, ks, ps, seed=s, offset=o, out=lb.view(torch.int32), logprob_out=lb)
    with pytest.raises(ValueError, match="overlap"):
        sample("top_k_sampling_from_probs", w, ks, seed=s, offset=o, out=ks)
    ks64 = ks.to(torch.int64)  # the caller's own int64 tensor, not the kernel's int32 copy of it
    with pytest.raises(ValueError, match="overlap"):
        sample("top_k_sampling_from_probs", w, ks64, seed=s, offset=o, out=ks64.view(torch.int32)[:M])
    # inputs are checked as passed: a one-value seed the call broadcasts into a new tensor and a negative view the call
    # resolves into a copy still overlap the output through the caller's own storage
    keys64 = torch.zeros(M, dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="overlap"):
        sample("top_k_sampling_from_probs", w, ks, seed=keys64[:1], offset=o, out=keys64.view(torch.int32)[:M])
    stored = -x  # x's values stored negated; the negative view over them reads x
    with pytest.raises(ValueError, match="overlap"):
        sample(op, torch._neg_view(stored), ks, ps, seed=s, offset=o, kept_logprob_out=stored.view(-1)[: 2 * M].view(torch.float32))
    with pytest.raises(ValueError, match="overlap"):
        log_probs(torch._neg_view(stored), ref_t.long(), None, top_k=ks, top_p=ps, out=stored.view(-1)[: 2 * M].view(torch.float32))
    # an int64 samples buffer (the gather's dtype contract) overlapping a log-probability buffer
    idx = torch.arange(M, device="cuda")
    arena = torch.empty(2 * M, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="overlap"):
        sample(op, x, ks, ps, indices=idx, seed=s, offset=o, out=arena.view(torch.int64), kept_logprob_out=arena[:M])
    # autograd: a buffer saved for backward makes backward raise PyTorch's in-place error; a buffer that requires grad, or
    # an inference tensor outside torch.inference_mode(), is refused (the kernel writes it outside autograd)
    wg = torch.ones(M, device="cuda", requires_grad=True)
    saved = torch.zeros(M, device="cuda")
    loss = (wg * saved).sum()
    sample(op, x, ks, ps, seed=s, offset=o, kept_logprob_out=saved)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()
    with pytest.raises(ValueError, match="requires grad"):
        sample(op, x, ks, ps, seed=s, offset=o, logprob_out=torch.zeros(M, device="cuda", requires_grad=True))
    with pytest.raises(ValueError, match="requires grad"):
        log_probs(x, ref_t.long(), None, top_k=ks, top_p=ps, out=torch.zeros(M, device="cuda").requires_grad_())
    with torch.inference_mode():
        inf = torch.empty(M, dtype=torch.int32, device="cuda")
        assert sample("top_k_sampling_from_probs", w, ks, seed=s, offset=o, out=inf)["samples"] is inf
    assert torch.equal(inf, ref)
    with pytest.raises(ValueError, match="inference"):
        sample("top_k_sampling_from_probs", w, ks, seed=s, offset=o, out=inf)


@pytest.mark.L0
def test_gate_runs_once_per_public_call(sampling_device, monkeypatch):
    """Each public truncated draw, and ``log_probs_forward`` with a filter, runs the device and DSL gate once: the class
    entry's, not once per layer of the call."""
    from cudnn.sampling.batch_invariant import api as sapi
    from cudnn.sampling.batch_invariant.draw_support_api import CLASS

    runs = []
    gate = sapi.check_device
    monkeypatch.setattr(sapi, "check_device", lambda *a, **k: (runs.append(a[1]), gate(*a, **k))[1])
    N, M = 1000, 3
    w = weights(M, N, torch.bfloat16)
    x = tied_logits(M, N, torch.bfloat16)
    s, o = keys(M, 6)
    ids = torch.zeros(M, dtype=torch.int64, device="cuda")
    kw = dict(seed=s, offset=o)
    for call in (
        lambda: sample("top_k_sampling_from_probs", w, 5, return_valid=True, **kw),
        lambda: sample("top_p_sampling_from_probs", w, 0.9, **kw),
        lambda: sample("min_p_sampling_from_probs", w, 0.1, **kw),
        lambda: sample("top_k_top_p_sampling_from_probs", w, 5, 0.9, indices=torch.tensor([2, 0, 1], device="cuda"), **kw),
        lambda: sample("top_k_top_p_sampling_from_logits", x, 5, 0.9, temperature=0.7, return_logprob=True, return_kept_logprob=True, **kw),
        lambda: log_probs(x, ids, None, top_k=5, top_p=0.9),
    ):
        runs.clear()
        call()
        assert runs == [CLASS], runs


@pytest.mark.L0
def test_shapes_views_and_empty_batches(sampling_device):
    """3-D inputs (tokens of the leading shape; a per-row parameter of that shape, and one of another shape refused), a
    view into a wider tensor and a strided view (copied: a placement), M = 0, a gather from an empty source, the
    unsupported dtypes, and more output rows than one launch covers (zero-stride views of ``2^32 + 1`` rows, keys and ids)
    refused before any allocation."""
    from cudnn.sampling.batch_invariant._support import BatchInvariantUnsupportedError
    from cudnn.sampling.batch_invariant.draw_support_api import kept_log_probs

    N = 4096
    s, o = keys(6, 8)
    x3 = weights(6, N, torch.bfloat16).view(2, 3, N)
    t3, v3 = sample("top_k_sampling_from_probs", x3, 7, seed=s, offset=o, return_valid=True)
    assert t3.shape == (2, 3) and t3.dtype == torch.int32
    assert v3.shape == (2, 3) and v3.dtype == torch.bool
    flat = sample("top_k_sampling_from_probs", x3.view(6, N), 7, seed=s, offset=o)["samples"]
    assert torch.equal(t3.view(6), flat)
    ks = torch.tensor([[3, 7, 9], [1, N, 2]], dtype=torch.int32, device="cuda")
    t3 = sample("top_k_sampling_from_probs", x3, ks, seed=s, offset=o)["samples"]
    flat = sample("top_k_sampling_from_probs", x3.view(6, N), ks.view(6), seed=s, offset=o)["samples"]
    assert torch.equal(t3.view(6), flat)
    xl = tied_logits(6, N, torch.bfloat16).view(2, 3, N)
    t3 = sample("top_k_top_p_sampling_from_logits", xl, 7, 0.8, seed=s, offset=o)["samples"]
    flat = sample("top_k_top_p_sampling_from_logits", xl.view(6, N), 7, 0.8, seed=s, offset=o)["samples"]
    assert torch.equal(t3.view(6), flat)
    # a per-row filter tensor of another shape (a transposed or reshaped one: another row's value at each row once read
    # flattened) is refused; under a gather the tensor is per source row, (source rows,) or the input's leading shape
    ids3 = torch.zeros(2, 3, dtype=torch.int64, device="cuda")
    idx = torch.tensor([5, 0, 3, 3], device="cuda")
    for bad in (ks.t(), ks.reshape(6, 1), ks.reshape(1, 6)):
        with pytest.raises(ValueError, match="top_k"):
            sample("top_k_sampling_from_probs", x3, bad, seed=s, offset=o)
        with pytest.raises(ValueError, match="top_k"):
            log_probs(xl, ids3, None, top_k=bad)
        with pytest.raises(ValueError, match="source row"):
            sample("top_k_sampling_from_probs", x3, bad, indices=idx, seed=s[:4], offset=o[:4])
    got = sample("top_k_sampling_from_probs", x3, ks, indices=idx, seed=s[:4], offset=o[:4])["samples"]
    assert torch.equal(got, sample("top_k_sampling_from_probs", x3, ks.view(6), indices=idx, seed=s[:4], offset=o[:4])["samples"])
    wide = weights(6, 2 * N, torch.bfloat16, seed=1)
    for v in (wide[:, :N], wide[:, ::2]):
        got = sample("top_k_sampling_from_probs", v, 7, seed=s, offset=o)["samples"]
        want = sample("top_k_sampling_from_probs", v.contiguous(), 7, seed=s, offset=o)["samples"]
        assert torch.equal(got, want)
    x0 = torch.empty(0, N, device="cuda", dtype=torch.bfloat16)
    e = torch.empty(0, dtype=torch.int64, device="cuda")
    t0, v0 = sample("top_k_sampling_from_probs", x0, 7, seed=e, offset=e, return_valid=True)
    assert t0.shape == (0,) and v0.shape == (0,)
    t0 = sample("top_k_top_p_sampling_from_logits", x0, 7, 0.8, seed=e, offset=e)["samples"]
    assert t0.shape == (0,)
    r = probs_draw(x0, s[:2], o[:2], top_k=7, indices=torch.tensor([0, 1], device="cuda"))
    assert torch.equal(r["samples"], torch.tensor([-1, -1], dtype=torch.int32, device="cuda")) and not bool(r["valid"].any())
    for dt in (torch.float64, torch.int32):
        with pytest.raises(BatchInvariantUnsupportedError):
            sample(
                "top_k_sampling_from_probs",
                torch.zeros(2, N, device="cuda", dtype=dt),
                7,
                seed=s[:2],
                offset=o[:2],
            )
    huge = torch.zeros(1, 1, device="cuda", dtype=torch.bfloat16).expand(2**32 + 1, 1)
    huge_ids = torch.zeros(1, dtype=torch.int64, device="cuda").expand(2**32 + 1)  # the keys and the token ids
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    one_row_per_cta = C.parse_config("T32_R1_V1")  # whatever the default picks
    with pytest.raises(BatchInvariantUnsupportedError, match=r"support\.row\.v1.*2\^31 - 1"):
        probs_draw(huge, huge_ids, huge_ids, top_k=1, config=one_row_per_cta)
    with pytest.raises(BatchInvariantUnsupportedError, match=r"support\.row\.v1.*2\^31 - 1"):
        kept_log_probs(huge, huge_ids, top_k=1, config=one_row_per_cta)
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations


@pytest.mark.L0
def test_refused_calls_copy_allocate_and_import_nothing(sampling_device, monkeypatch):
    """Every refusal of the truncated draws and of ``log_probs_forward`` with a filter comes before any copy, allocation
    or kernel import: with rows that the call would copy (a stride along the vocabulary), a filter value outside its
    range (one that rounds to infinity in FP32 included, with a row's Python-int keys that the call would write into new
    tensors), a filter tensor of another length or shape, a scalar temperature outside FP32's normal range, a key shared
    by several rows (on the generic entry), token ids of another shape and an ``out`` buffer of another dtype raise their
    errors while the kernel's module is blocked, and the allocator sees no allocation."""
    N, M = 1000, 6
    ws = weights(M, 2 * N, torch.float32)[:, ::2]  # rows with a stride along the vocabulary: copied before the launch
    xs = tied_logits(M, 2 * N, torch.bfloat16)[:, ::2]
    s, o = keys(M, 9)
    ids = torch.zeros(M, dtype=torch.int64, device="cuda")
    ids_k = torch.zeros(M, 2, dtype=torch.int64, device="cuda")
    ks_short = torch.ones(M - 1, dtype=torch.int32, device="cuda")
    ks_2d = torch.ones(2, M // 2, dtype=torch.int32, device="cuda")  # M values, in another shape than the rows'
    fp32_out = torch.empty(M, device="cuda")  # the tokens are int32
    op = "top_k_top_p_sampling_from_logits"
    refusals = (
        ("top_p", lambda: sample("top_p_sampling_from_probs", ws, -0.5, seed=s, offset=o)),
        ("min_p", lambda: sample("min_p_sampling_from_probs", ws, float("inf"), seed=s, offset=o)),
        ("FP32", lambda: sample("top_p_sampling_from_probs", ws[:1], 1e39, seed=3, offset=4)),  # one row's Python-int keys
        ("FP32", lambda: log_probs(xs, ids, None, min_p=1e39)),
        ("top_k", lambda: sample("top_k_sampling_from_probs", ws, 2**40, seed=s, offset=o)),
        ("top_k", lambda: sample("top_k_sampling_from_probs", ws, ks_short, seed=s, offset=o)),
        ("top_k", lambda: sample("top_k_sampling_from_probs", ws, ks_2d, seed=s, offset=o)),
        ("FP32", lambda: sample(op, xs, 5, 0.9, seed=s, offset=o, temperature=1e100)),
        ("one key per output row", lambda: probs_draw(ws, 3, 4, top_k=5)),
        ("dtype", lambda: sample("top_k_sampling_from_probs", ws, 5, seed=s, offset=o, out=fp32_out)),
        ("FP32", lambda: log_probs(xs, ids, 1e100, top_k=5)),
        ("one token id per row", lambda: log_probs(xs, ids_k, None, top_p=0.9)),
        ("top_p", lambda: log_probs(xs, ids, None, top_p=-1.0)),
    )
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "cudnn.sampling.batch_invariant.draw_support_kernel", None)  # an import of the kernel now fails
        for match, call in refusals:
            allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
            with pytest.raises(ValueError, match=match):
                call()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations, match


@pytest.mark.L0
def test_ops_carry_the_api_marker_and_range_each_launch(sampling_device, monkeypatch):
    """The five truncated draws are marked experimental (``cudnn._api``) under their ``cudnn.ops.sampling`` names; with
    NVTX ranges on, a call is one API range around one kernel range, ``cudnn.kernel.<op>_fwd``, and ``log_probs_forward``
    with a filter ranges its launch as ``cudnn.kernel.log_probs_fwd``, as it does without one."""
    from cudnn import _api

    fns = {name: getattr(cudnn.ops.sampling, public_name(name)) for name in ENTRIES + ("log_probs",)}
    for name in ENTRIES:
        assert _api.api_info(fns[name]) == _api.ApiInfo(f"cudnn.ops.sampling.{public_name(name)}", "experimental")
    events = []
    monkeypatch.setattr(_api, "enabled", True)
    monkeypatch.setattr(_api, "push", lambda name: events.append(("push", name)))
    monkeypatch.setattr(_api, "pop", lambda: events.append(("pop",)))
    # marked at import with the ranges off, so returned unwrapped: mark them again with the ranges on, under the recorded names
    ops = {name: _api.cudnn_api(stability="experimental", name=_api.api_info(fn).name)(inspect.unwrap(fn)) for name, fn in fns.items()}
    w = weights(3, 1000, torch.bfloat16)
    x = tied_logits(3, 1000, torch.bfloat16)
    s, o = keys(3, 5)
    kw = dict(batch_invariant=True, seed=s, offset=o)
    ops["top_k_sampling_from_probs"](w, 5, **kw)
    ops["top_p_sampling_from_probs"](w, 0.9, **kw)
    ops["min_p_sampling_from_probs"](w, 0.1, **kw)
    ops["top_k_top_p_sampling_from_probs"](w, 5, 0.9, **kw)
    ops["top_k_top_p_sampling_from_logits"](x, 5, 0.9, **kw)
    ops["log_probs"](x, torch.zeros(3, dtype=torch.int64, device="cuda"), batch_invariant=True, top_k=5)
    pushed = [event[1] for event in events if event[0] == "push"]
    assert pushed == [label for name in ENTRIES + ("log_probs",) for label in (f"cudnn.ops.sampling.{public_name(name)}", f"cudnn.kernel.{name}_fwd")]
    assert len(events) == 2 * len(pushed)


NEG_WHERE = ["probs", "top_k", "top_p", "min_p", "indices", "logits", "temperature", "kept_logprob_out"]
NEG_WHERE += ["log_probs_logits", "log_probs_token_ids", "log_probs_top_k", "log_probs_out"]


@pytest.mark.L0
@pytest.mark.parametrize("where", NEG_WHERE)
def test_negative_views_are_read_by_their_logical_values(sampling_device, where):
    """A view carrying PyTorch's negative bit (contiguous, its stored values the negated logical ones) is read by its
    logical values: negative probabilities, filter tensors (per output row, and per source row under a gather), indices,
    logits and temperature give the bits of the resolved tensors, and so do the logits, token ids and filter tensors of
    ``log_probs_forward`` with filters; a negative ``kept_logprob_out`` / ``out`` view is refused with ``ValueError``."""
    N, M = 1000, 6
    w = weights(M, N, torch.float32)
    x = tied_logits(M, N, torch.bfloat16, seed=2)
    s, o = keys(M, 4)
    ks = torch.tensor([1, 5, 0, N, 50, 7], dtype=torch.int32, device="cuda")
    ps = torch.tensor([0.9, 0.5, 0.0, 1.0, 0.3, 0.99], device="cuda")
    filt = {"top_k": ("top_k_sampling_from_probs", ks), "top_p": ("top_p_sampling_from_probs", ps)}
    filt["min_p"] = ("min_p_sampling_from_probs", uniform_rows(M, 4, scale=0.5))
    temps = uniform_rows(M, 2, shift=0.5)
    ids = x.float().argmax(dim=1)  # kept wherever a row keeps anything (so the negated logits would read -inf there)
    op = "top_k_top_p_sampling_from_logits"

    def neg(t):
        v = torch._neg_view(-t)  # the logical values of t, stored negated
        assert v.is_neg() and v.is_contiguous() and torch.equal(v.resolve_neg(), t)
        return v

    if where == "probs":
        assert_bitwise(sample("top_k_sampling_from_probs", neg(w), ks, seed=s, offset=o), sample("top_k_sampling_from_probs", w, ks, seed=s, offset=o), where)
    elif where in filt:
        name, v = filt[where]
        assert_bitwise(sample(name, w, neg(v), seed=s, offset=o), sample(name, w, v, seed=s, offset=o), where)
    elif where == "indices":  # and the per-source-row filters a gather reads at indices[i]
        idx = torch.tensor([3, 0, 0, 5, 1, 3], device="cuda")
        want = sample("top_k_top_p_sampling_from_probs", w, ks, ps, indices=idx, seed=s, offset=o)
        assert_bitwise(sample("top_k_top_p_sampling_from_probs", w, ks, ps, indices=neg(idx), seed=s, offset=o), want, where)
        assert_bitwise(sample("top_k_top_p_sampling_from_probs", w, neg(ks), neg(ps), indices=idx, seed=s, offset=o), want, f"{where} filters")
    elif where == "logits":
        kw = dict(seed=s, offset=o, return_logprob=True, return_kept_logprob=True)
        assert_bitwise(sample(op, neg(x), ks, ps, **kw), sample(op, x, ks, ps, **kw), where)
    elif where == "temperature":
        assert_bitwise(sample(op, x, ks, ps, seed=s, offset=o, temperature=neg(temps)), sample(op, x, ks, ps, seed=s, offset=o, temperature=temps), where)
    elif where == "kept_logprob_out":
        with pytest.raises(ValueError, match="negative"):
            sample(op, x, ks, ps, seed=s, offset=o, kept_logprob_out=neg(torch.zeros(M, device="cuda")))
    elif where == "log_probs_out":
        with pytest.raises(ValueError, match="negative"):
            log_probs(x, ids, None, top_k=ks, top_p=ps, out=neg(torch.zeros(M, device="cuda")))
    else:
        args = {"log_probs_logits": (neg(x), ids, ks), "log_probs_token_ids": (x, neg(ids), ks), "log_probs_top_k": (x, ids, neg(ks))}[where]
        got = log_probs(args[0], args[1], None, top_k=args[2], top_p=ps)
        assert_bitwise({"log_probs": got}, {"log_probs": log_probs(x, ids, None, top_k=ks, top_p=ps)}, where)


# ===== the score form: log_probs under the sampler's filters (the trainer-side kept-set log-probability) ==================
def _score_ids(mask: torch.Tensor, N: int, seed: int = 3) -> torch.Tensor:
    """One id per row: kept and dropped tokens in turn (the exact model's mask), an id outside ``[0, N)`` every fifth row."""
    g = torch.Generator().manual_seed(seed)
    M = mask.shape[0]
    ids = torch.zeros(M, dtype=torch.int64)
    for r in range(M):
        kept = mask[r].nonzero().flatten()
        dropped = (~mask[r]).nonzero().flatten()
        if r % 5 == 4:
            ids[r] = N if r % 2 else -1
        elif (r % 2 == 0 and len(kept)) or not len(dropped):
            ids[r] = kept[int(torch.randint(len(kept), (1,), generator=g))] if len(kept) else 0
        else:
            ids[r] = dropped[int(torch.randint(len(dropped), (1,), generator=g))]
    return ids


def _bits_equal_nan(a: torch.Tensor, b: torch.Tensor) -> bool:
    a, b = a.detach().cpu().float(), b.detach().cpu().float()
    if not torch.equal(a.isnan(), b.isnan()):
        return False
    ok = ~a.isnan()
    return torch.equal(a[ok].view(torch.int32), b[ok].view(torch.int32))


def _lp_kw(kw, sl=None):
    """The public ``log_probs_forward`` keywords from ``params``' generic ones (``order`` -> ``filter_apply_order``), sliced."""
    out = {}
    for k, v in kw.items():
        if k == "order":
            out["filter_apply_order"] = v
        else:
            out[k] = v[sl] if (sl is not None and isinstance(v, torch.Tensor)) else v
    return out


@pytest.mark.parametrize("dtype,N,sweep", _cells(NS, NS_L0))
def test_kept_log_probs_match_exact_model_across_configs(sampling_device, dtype, N, sweep):
    """``log_probs_forward(logits, ids, T, batch_invariant=True, top_k / top_p / min_p)``: the given token's
    log-probability under the kept set equals the exact model bit for bit -- kept tokens, dropped tokens (``-inf``), ids
    outside ``[0, N)`` (NaN), rows with nothing kept (NaN) -- for both filter sets of the vocabulary, a constant and a
    per-row temperature, at the dispatcher's pick and (the member sweep) in every configuration of the suite (R3), and a
    row alone gives the bits it gives in the batch (R2)."""
    from cudnn.sampling.batch_invariant.draw_support_api import kept_log_probs

    M, eb = 12, dtype.itemsize
    sm = C.device_sm_count(torch.device("cuda"))
    x = tied_logits(M, N, dtype)
    saw_inf = False  # a dropped token of a valid row: not every filter set has one on tied rows (ties keep everything)
    for fset in SETS_BY_N[N]:
        kw, filters = params(fset, M, N)
        for temp in (
            None,
            torch.rand(M, generator=torch.Generator().manual_seed(7)) * 1.5 + 0.5,
        ):
            mask = support_reference(x, filters, from_logits=True, temperature=temp)["mask"]
            ids = _score_ids(mask, N)
            ref = kept_log_probs_reference(x, ids.tolist(), filters, temperature=temp)
            assert ref.isnan().any() and ref.isfinite().any(), "kept and bad ids"
            saw_inf = saw_inf or bool(ref.isinf().any())
            tc = temp.cuda() if temp is not None else None
            for cfg in (_configs(N, eb) if sweep else []) + [DS.support_config(N, 12, eb, sm)]:
                got = kept_log_probs(x, ids.cuda(), tc, config=cfg, **kw)["kept_logp"]
                assert got.shape == (M,) and got.dtype == torch.float32
                assert _bits_equal_nan(got, ref), (
                    dtype,
                    N,
                    fset,
                    temp is not None,
                    cfg.describe(),
                )
            got = log_probs(x, ids.cuda(), tc, **_lp_kw(kw))
            assert _bits_equal_nan(got, ref)
            for r in (0, 1, M - 1):  # a row alone
                one = log_probs(
                    x[r : r + 1],
                    ids[r : r + 1].cuda(),
                    tc[r : r + 1] if tc is not None else None,
                    **_lp_kw(kw, slice(r, r + 1)),
                )
                assert _bits_equal_nan(one, ref[r : r + 1]), ("row alone", r)
    assert saw_inf, "no filter set of this vocabulary dropped a token of a valid row"


@pytest.mark.parametrize("N", [pytest.param(1000, marks=pytest.mark.L0), pytest.param(32768, marks=pytest.mark.L1)])
def test_kept_log_probs_equal_the_sampler_at_the_drawn_token(sampling_device, N):
    """The trainer's re-score is the engine's value: ``log_probs_forward(logits, tokens, T, top_k / top_p[, min_p])`` at
    the drawn tokens equals the sampler's ``kept_logp`` bit for bit, and without the filters its ``logp`` (R4); an invalid
    row is NaN on both sides; the caller-owned ``out=`` is written in place and returned."""
    from cudnn.sampling.batch_invariant.draw_support_api import draw_support

    M = 12
    x = tied_logits(M, N, torch.bfloat16)
    s, o = keys(M)
    temp = (torch.rand(M, generator=torch.Generator().manual_seed(9)) * 1.5 + 0.5).cuda()
    for fset in ("kp", "kpm"):
        kw, _ = params(fset, M, N)
        res = draw_support(
            x,
            s,
            o,
            from_logits=True,
            temperature=temp,
            return_logprob=True,
            return_kept_logprob=True,
            **kw,
        )
        tok, valid = res["samples"], res["valid"]
        assert valid.any()
        got_k = log_probs(x, tok, temp, **_lp_kw(kw))
        got_full = log_probs(x, tok, temp)
        assert _bits_equal_nan(got_k[valid], res["kept_logp"][valid]), fset
        assert _bits_equal_nan(got_full[valid], res["logp"][valid]), fset
        assert got_k[~valid].isnan().all() and res["kept_logp"][~valid].isnan().all()
        buf = torch.empty(M, dtype=torch.float32, device="cuda")
        r = log_probs(x, tok, temp, out=buf, **_lp_kw(kw))
        assert r is buf and _bits_equal_nan(buf, got_k)


@pytest.mark.L0
def test_kept_log_probs_without_a_cut_equal_log_probs(sampling_device):
    """``top_p = 1`` keeps every positive weight and ``top_k >= N`` everything, so the masked tree is the row's own sum tree
    and the kept-set value is ``log_probs_forward`` bit for bit; ``top_k = 0`` keeps nothing (NaN); the op's contract: one
    id per row, no ``return_lse`` under a filter, int ids only."""
    from cudnn.sampling.batch_invariant._support import BatchInvariantUnsupportedError

    N, M = 4097, 8
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(M, N, generator=g) * 2).to(torch.bfloat16).cuda()  # dense rows: every weight positive
    ids = torch.randint(0, N, (M,), generator=g).cuda()
    plain = log_probs(x, ids, 0.7)
    assert plain.isfinite().all()
    got = log_probs(x, ids, 0.7, top_p=1.0)
    assert _bits_equal_nan(got, plain)
    got = log_probs(x, ids, 0.7, top_k=N)
    assert _bits_equal_nan(got, plain)
    got = log_probs(x, ids, 0.7, top_k=N + 5, top_p=1.0)
    assert _bits_equal_nan(got, plain)
    got = log_probs(x, ids, 0.7, top_k=0)
    assert got.isnan().all()
    # a zero weight (an underflowed logit of the tied / adversarial rows) is never kept by top-p -- ``-inf`` -- while
    # ``top_k >= N`` keeps it: there the kept-set value is ``log_probs_forward`` at every token
    xa = tied_logits(M, N, torch.bfloat16)
    pa = log_probs(xa, ids, 0.7)
    sup = support_reference(xa, [Filters(top_p=1.0)] * M, from_logits=True, temperature=0.7)
    kp = log_probs(xa, ids, 0.7, top_p=1.0).cpu()
    got = log_probs(xa, ids, 0.7, top_k=N)
    assert _bits_equal_nan(got, pa)
    # one filter: both orders keep the same set, so the bytes are the same (only the receipt names the order)
    assert _bits_equal_nan(log_probs(xa, ids, 0.7, top_k=900), log_probs(xa, ids, 0.7, top_k=900, filter_apply_order="joint"))
    for r in range(M):
        if not (0 < float(sup["mass"][r]) < float("inf")):
            assert kp[r].isnan() and pa[r].isnan()
        elif bool(sup["mask"][r, int(ids[r])]):
            assert kp[r].view(torch.int32) == pa[r].cpu().view(torch.int32)
        else:
            assert kp[r] == float("-inf") and pa[r].isfinite()
    with pytest.raises(ValueError, match="return_lse"):
        cudnn.ops.sampling.log_probs_forward(x, ids, batch_invariant=True, top_k=5, return_lse=True)
    with pytest.raises(ValueError, match="lse_out"):  # the error names the argument passed
        cudnn.ops.sampling.log_probs_forward(x, ids, batch_invariant=True, top_k=5, lse_out=torch.empty(M, device="cuda"))
    with pytest.raises(ValueError, match="one token id per row"):
        log_probs(x, ids.view(M, 1), top_k=5)
    with pytest.raises(BatchInvariantUnsupportedError):
        log_probs(x, ids.float(), top_k=5)


@pytest.mark.parametrize("sweep", [pytest.param(False, marks=pytest.mark.L0, id="pick"), pytest.param(True, marks=pytest.mark.L1, id="members")])
def test_negative_weights_make_the_row_invalid_on_every_placement(sampling_device, sweep):
    """A probability row with a negative weight is outside the class (``support_spec.pattern``: weights are non-negative)
    and is invalid -- token -1, no validity, NaN mass -- on every path: the kept-set list (k <= 64), the dense sweeps (k
    above the list, top-p alone, min-p alone), the joint order, at the dispatcher's pick and (the member sweep) on the
    re-read, cluster and staged members; ``-0.0`` is a zero and the other rows are untouched, as the exact model declares.
    A NaN weight of either sign invalidates the row as well."""
    M = 8
    for N, dtype in ((1000, torch.float32), (4097, torch.bfloat16)):
        w = weights(M, N, dtype, seed=9)
        w[1] = -(w[1].abs() + 1e-3)  # every weight negative
        w[2, 5] = -0.4  # one negative weight among positives
        w[3, 7] = -0.0  # a signed zero: a zero, the row stays valid
        w[4, 11] = -(2.0**-60)  # a tiny negative weight
        if dtype == torch.float32:
            w.view(torch.int32)[6, 3] = -4194304  # 0xFFC00000: a NaN with the sign bit set
        else:
            w.view(torch.int16)[6, 3] = -64  # bf16 0xFFC0: a NaN with the sign bit set
        w[7, 9] = float("nan")  # a NaN with the sign bit clear: NaN mass, invalid as before
        s, o = keys(M, 7)

        def full(v, dt=torch.float32):
            return torch.full((M,), v, dtype=dt, device="cuda")

        cases = (
            (
                {"top_k": full(2, torch.int32), "top_p": full(0.9)},
                Filters(top_k=2, top_p=0.9),
            ),
            (
                {"top_k": full(40, torch.int32), "top_p": full(0.9)},
                Filters(top_k=40, top_p=0.9),
            ),
            (
                {"top_k": full(200, torch.int32), "top_p": full(0.9)},
                Filters(top_k=200, top_p=0.9),
            ),
            ({"top_k": full(8, torch.int32)}, Filters(top_k=8)),
            ({"top_p": full(0.9)}, Filters(top_p=0.9)),
            ({"min_p": full(0.1)}, Filters(min_p=0.1)),
            (
                {"top_k": full(5, torch.int32), "top_p": full(0.9), "order": "joint"},
                Filters(top_k=5, top_p=0.9, order="joint"),
            ),
        )
        cfgs = (_configs(N, dtype.itemsize, k=5) if sweep else []) + [None]
        for kw, f in cases:
            ref = DR.draw_support_reference(w, s.tolist(), o.tolist(), [f] * M)
            assert not ref["valid"][[1, 2, 4, 6, 7]].any() and bool(ref["valid"][0]) and bool(ref["valid"][3]), f
            for cfg in cfgs:
                r = probs_draw(w, s, o, config=cfg, **kw)
                _same(r, ref, label=f"{f} {cfg.describe() if cfg else 'default'}")
                assert torch.equal(
                    r["samples"][[1, 2, 4, 6, 7]].cpu().long(),
                    torch.full((5,), -1, dtype=torch.int64),
                )
                assert bool(torch.isnan(r["mass"][[1, 2, 4, 6, 7]]).all())
        # k <= 0 keeps nothing: every row invalid, the negative rows with the contract's NaN mass (no count pass runs for
        # them: the dense tail's flagged leaves report it), the others with the empty kept set's +0
        kw0 = {"top_k": full(0, torch.int32)}
        ref0 = DR.draw_support_reference(w, s.tolist(), o.tolist(), [Filters(top_k=0)] * M)
        assert not ref0["valid"].any() and bool(torch.isnan(ref0["mass"][[1, 2, 4, 6, 7]]).all()) and float(ref0["mass"][0]) == 0.0
        for cfg in cfgs:
            r = probs_draw(w, s, o, config=cfg, **kw0)
            _same(r, ref0, label=f"top_k=0 {cfg.describe() if cfg else 'default'}")


@pytest.mark.parametrize("sweep", [pytest.param(False, marks=pytest.mark.L0, id="pick"), pytest.param(True, marks=pytest.mark.L1, id="members")])
def test_nan_logits_under_a_top_k_cut(sampling_device, sweep):
    """A NaN logit makes the row invalid in every filter set and order, as the exact model declares, also under a top-k
    cut with ``0 < k < N`` that runs first (top-k alone, or ``"top_k_first"`` with top-p), where FlashInfer e9d1911de's
    kernel can keep such a row valid: token -1 and a NaN kept mass, ``logp`` and ``kept_logp``, every row equal to the
    exact model (a ``+inf`` logit, a row of ``-inf`` logits and the control row among them), ``log_probs_forward``
    with the filters NaN at every id of such a row, and the plain draw ``-1``. On every placement (the member sweep)."""
    from cudnn.sampling.batch_invariant.draw_support_api import draw_support

    N = 1000
    x = torch.randn(8, N, generator=torch.Generator().manual_seed(N)) * 3.0  # FP32 logits without tied weights
    top = x.argsort(dim=1, descending=True)
    nans = [[7], [int(top[1, 0])], [int(top[2, 30])], [7, int(top[3, 0])], [int(top[4, i]) for i in range(3)], [N - 1, 3, 11]]
    for r, cols in enumerate(nans):
        x[r, cols] = float("nan")
    x[6, 5] = float("inf")
    x[7] = float("-inf")
    x = torch.cat([x, torch.randn(1, N, generator=torch.Generator().manual_seed(1)) * 3.0])  # row 8: the control
    xc = x.cuda()
    s, o = torch.arange(100, 109, device="cuda"), torch.zeros(9, dtype=torch.int64, device="cuda")
    ids = torch.cat([top[:, 0], x[8:].argmax(dim=1)]).cuda()
    kw = dict(from_logits=True, return_logprob=True, return_kept_logprob=True)
    sets = [{"top_k": k} for k in (2, 10, 50, 64, 100, N)] + [
        {"top_k": 50, "top_p": 0.9},
        {"top_k": 50, "top_p": 0.9, "order": "joint"},
        {"top_p": 0.9},
        {"min_p": 0.05},
    ]
    refs = [DR.draw_support_reference(x, s.tolist(), o.tolist(), [Filters(**f)] * 9, from_logits=True) for f in sets]
    for cfg in (_configs(N, 4, k=5) if sweep else []) + [None]:
        for f, ref in zip(sets, refs):
            r = draw_support(xc, s, o, config=cfg, **kw, **f)
            assert not bool(r["valid"][:8].any()) and bool(r["valid"][8]), f
            _same(r, ref, lp=True, lpk=True, label=f"{f} {cfg.describe() if cfg else 'default'}")
    plain = cudnn.ops.sampling.from_logits_forward(xc, batch_invariant=True, seed=s, offset=o)["samples"]
    assert bool((plain[:8] == -1).all()) and int(plain[8]) >= 0
    for f in sets:
        lp = log_probs(xc, ids, None, **_lp_kw(f))
        assert lp[:8].isnan().all() and _bits_equal_nan(lp, kept_log_probs_reference(x, ids.tolist(), [Filters(**f)] * 9)), f


@pytest.mark.L0
def test_fewer_candidates_than_top_k_on_a_cluster_make_the_row_invalid(sampling_device):
    """A row with fewer candidates than ``top_k`` (negative probabilities, or NaN logits, with ``top_k`` close to ``N``)
    leaves the count selection's first pass without a hit, so every candidate enters the candidate lists; on a cluster
    member the count tail's gather reads a peer's list up to its capacity only, and the call returns that row invalid
    (token -1, NaN kept mass) and the other row as the exact model draws it. A read past the end of the list ran outside
    the peer's shared memory and failed the launch."""
    N, cfg = 4097, C.parse_config("T256_R1_V1_C2")
    g = torch.Generator().manual_seed(11)
    w = torch.rand(2, N, generator=g) ** 4
    w[0, :2] = -0.25  # two negative weights: N - 2 candidates for top_k = N - 1
    x = torch.randn(2, N, generator=g) * 3.0
    x[0, :2] = float("nan")
    s, o = keys(2, 11)
    for inp, draw in ((w, probs_draw), (x, logits_draw)):
        r = draw(inp.cuda(), s, o, top_k=N - 1, config=cfg)
        ref = DR.draw_support_reference(inp, s.tolist(), o.tolist(), [Filters(top_k=N - 1)] * 2, from_logits=draw is logits_draw)
        assert not bool(ref["valid"][0]) and bool(ref["valid"][1])
        _same(r, ref, label=draw.__name__)


@pytest.mark.L1
@pytest.mark.parametrize("dtype", DT, ids=["f32", "bf16"])
def test_kept_set_list_path_at_large_vocabularies(sampling_device, dtype):
    """The kept-set list path (top-k of 33..64 then top-p, and top-k alone) at the large vocabularies against the exact
    model: the exact-model tests draw k up to N / 2, so at 32768 and above few of their rows take the list."""
    M = 5
    ks = torch.tensor([33, 40, 48, 64, 50], dtype=torch.int32)
    for N in (32768, N_BIG):
        w = weights(M, N, dtype, seed=11)
        s, o = keys(M, 13)
        for kw, filters in (
            (
                {"top_k": ks.cuda(), "top_p": torch.full((M,), 0.9, device="cuda")},
                [Filters(top_k=int(k), top_p=0.9) for k in ks],
            ),
            ({"top_k": ks.cuda()}, [Filters(top_k=int(k)) for k in ks]),
        ):
            ref = DR.draw_support_reference(w, s.tolist(), o.tolist(), filters)
            for cfg in _configs(N, dtype.itemsize, k=2) + [None]:
                r = probs_draw(w, s, o, config=cfg, **kw)
                _same(
                    r,
                    ref,
                    label=f"N={N} {sorted(kw)} {cfg.describe() if cfg else 'default'}",
                )


# ------------------------------------------------------------------------------------------------ FlashInfer parity
#: The parity vocabularies (the truncated draws serve rows up to 2^19 fp32 / 2^20 16-bit elements); the L0 cells take one
#: vocabulary per dtype.
PARITY_NS = [64, 1000, 4097, 32000, 151936, 152064, 262208]
PARITY_L0 = {torch.float32: 1000, torch.bfloat16: 32000, torch.float16: 4097}


def _parity_cells():
    return [pytest.param(dt, N, marks=pytest.mark.L0 if PARITY_L0[dt] == N else pytest.mark.L1, id=f"{_DS[dt]}-{N}") for N in PARITY_NS for dt in DT_MODEL]


def _fi_outputs(names, result):
    """FlashInfer's tuple (or lone tensor) as a dict of the frontend's ``TupleDict`` keys, in the tuple's order."""
    return dict(zip(names, result if isinstance(result, tuple) else (result,), strict=True))


@pytest.mark.parametrize("dtype,N", _parity_cells())
def test_matches_flashinfer_batch_invariant_bitwise(sampling_device, dtype, N):
    """The frontend's ops are FlashInfer's batch-invariant truncated draws bit for bit on the same inputs (built on the
    CPU): tokens and validity of the four probability samplers (per-row and scalar parameters, both orders, an int64
    gather with per-source-row filters), tokens and both log-probabilities of the logits sampler under no, a scalar and a
    per-row temperature, the kept mass of the generic entries, and the kept-set log-probability of ``log_probs_forward``;
    the ``TupleDict`` keys are FlashInfer's tuple order. Rows with a NaN logit are the exception: invalid, as the exact
    model declares, where FlashInfer's kernel can keep them valid."""
    from test_batch_invariant_sampling_determinism import _flashinfer

    flashinfer, _ = _flashinfer()
    from cudnn.sampling.batch_invariant.draw_support_api import draw_support, kept_log_probs
    from flashinfer.batch_invariant.sampling import draw_support_api as fi_dsapi

    M = 10
    w = weights(M, N, dtype, seed=N)
    x = tied_logits(M, N, dtype, seed=N)
    s, o = keys(M, N)
    kw, _ = params("kpm", M, N, seed=N)
    ks, ps, ms = kw["top_k"], kw["top_p"], kw["min_p"]
    temps = uniform_rows(M, N, shift=0.5)
    for op, args in (
        ("top_k_sampling_from_probs", (ks,)),
        ("top_k_sampling_from_probs", (7,)),
        ("top_p_sampling_from_probs", (ps,)),
        ("top_p_sampling_from_probs", (0.9,)),
        ("min_p_sampling_from_probs", (ms,)),
        ("min_p_sampling_from_probs", (0.05,)),
    ):
        got = sample(op, w, *args, seed=s, offset=o, return_valid=True)
        want = getattr(flashinfer.sampling, op)(w, *args, seed=s, offset=o, return_valid=True, batch_invariant=True)
        assert_bitwise(got, _fi_outputs(list(got.keys()), want), f"{op} {N}")
    for order in ("top_k_first", "joint"):
        got = sample("top_k_top_p_sampling_from_probs", w, ks, ps, filter_apply_order=order, seed=s, offset=o, return_valid=True)
        want = flashinfer.sampling.top_k_top_p_sampling_from_probs(
            w, ks, ps, filter_apply_order=order, seed=s, offset=o, return_valid=True, batch_invariant=True
        )
        assert_bitwise(got, _fi_outputs(list(got.keys()), want), f"top_k_top_p probs {order} {N}")
        for temperature in (None, 0.7, temps):
            got = sample(
                "top_k_top_p_sampling_from_logits",
                x,
                ks,
                ps,
                filter_apply_order=order,
                seed=s,
                offset=o,
                temperature=temperature,
                return_logprob=True,
                return_kept_logprob=True,
            )
            want = flashinfer.sampling.top_k_top_p_sampling_from_logits(
                x,
                ks,
                ps,
                filter_apply_order=order,
                seed=s,
                offset=o,
                batch_invariant=True,
                temperature=temperature,
                return_logprob=True,
                return_kept_logprob=True,
            )
            assert list(got.keys()) == ["samples", "logp", "kept_logp"]
            assert_bitwise(got, _fi_outputs(list(got.keys()), want), f"top_k_top_p logits {order} {N}")
    # an int64 gather with per-source-row filters and an index outside the source rows
    idx = torch.tensor([3, 0, M, 9, 9, 1, -1], device="cuda")
    sg, og = keys(idx.numel(), N + 1)
    got = sample("top_k_top_p_sampling_from_probs", w, ks, ps, indices=idx, seed=sg, offset=og, return_valid=True)
    want = flashinfer.sampling.top_k_top_p_sampling_from_probs(w, ks, ps, indices=idx, seed=sg, offset=og, return_valid=True, batch_invariant=True)
    assert_bitwise(got, _fi_outputs(list(got.keys()), want), f"gather {N}")
    # the generic entries (the kept mass, the validity) and the score form
    got = draw_support(w, s, o, top_k=ks, top_p=ps, min_p=ms, enable_pdl=_PDL)
    want = fi_dsapi.draw_support(w, s, o, top_k=ks, top_p=ps, min_p=ms, enable_pdl=_PDL)
    assert_bitwise(got, want, f"draw_support probs {N}")
    got = draw_support(x, s, o, from_logits=True, temperature=temps, top_k=ks, top_p=ps, return_logprob=True, return_kept_logprob=True, enable_pdl=_PDL)
    want = fi_dsapi.draw_support(
        x, s, o, from_logits=True, temperature=temps, top_k=ks, top_p=ps, return_logprob=True, return_kept_logprob=True, enable_pdl=_PDL
    )
    assert_bitwise(got, want, f"draw_support logits {N}")
    ids = torch.cat([got["samples"][: M - 2].long(), torch.tensor([N, -1], device="cuda")])
    for temperature, fkw in ((None, dict(top_k=ks, top_p=ps)), (temps, dict(top_p=ps, min_p=ms, filter_apply_order="joint")), (0.7, dict(top_k=40))):
        got = log_probs(x, ids, temperature, **fkw)
        want = flashinfer.sampling.log_probs(x, ids, temperature, batch_invariant=True, **fkw)
        assert_bitwise({"log_probs": got}, {"log_probs": want}, f"log_probs {sorted(fkw)} {N}")
    got = kept_log_probs(x, ids, temps, top_k=ks, top_p=ps, return_logprob=True, enable_pdl=_PDL)
    want = fi_dsapi.kept_log_probs(x, ids, temps, top_k=ks, top_p=ps, return_logprob=True, enable_pdl=_PDL)
    assert_bitwise(got, want, f"kept_log_probs {N}")
    # rows 0 and 1 with a NaN logit: invalid in both orders, as the exact model declares (FlashInfer e9d1911de's kernel keeps
    # such a row valid under a top-k cut that runs first); the other rows are FlashInfer's bytes
    xn = x.clone()
    xn[0, 5] = float("nan")
    xn[1, int(x[1].float().argmax())] = float("nan")
    for order in ("top_k_first", "joint"):
        got = draw_support(xn, s, o, from_logits=True, top_k=ks, top_p=ps, order=order, return_logprob=True, return_kept_logprob=True, enable_pdl=_PDL)
        want = fi_dsapi.draw_support(
            xn, s, o, from_logits=True, top_k=ks, top_p=ps, order=order, return_logprob=True, return_kept_logprob=True, enable_pdl=_PDL
        )
        assert_bitwise({k: v[2:] for k, v in got.items()}, {k: v[2:] for k, v in want.items()}, f"draw_support NaN logits {order} {N}")
        fs = [Filters(top_k=int(ks[r]), top_p=float(ps[r]), order=order) for r in range(M)]
        ref = DR.draw_support_reference(xn, s.tolist(), o.tolist(), fs, from_logits=True, rows=(0, 1))
        assert not bool(ref["valid"].any())
        _same({k: v[:2] for k, v in got.items()}, ref, lp=True, lpk=True, label=f"draw_support NaN logits {order} {N}")
    got = log_probs(xn, ids, None, top_k=40)
    want = flashinfer.sampling.log_probs(xn, ids, None, batch_invariant=True, top_k=40)
    assert_bitwise({"log_probs": got[2:]}, {"log_probs": want[2:]}, f"log_probs NaN logits {N}")
    assert got[:2].isnan().all() and _bits_equal_nan(got[:2], kept_log_probs_reference(xn[:2], ids[:2].tolist(), [Filters(top_k=40)] * 2))


#: Every truncated sampler's receipt form, and the kept-set log-probability's.
FP_FORMS = {
    "top_k_sampling_from_probs": ({},),
    "top_p_sampling_from_probs": ({},),
    "min_p_sampling_from_probs": ({},),
    "top_k_top_p_sampling_from_probs": ({}, {"filter_apply_order": "joint"}),
    "top_k_top_p_sampling_from_logits": (
        {},
        {"filter_apply_order": "joint"},
        {"temperature": True},
        {"filter_apply_order": "joint", "temperature": True},
    ),
    "log_probs": (
        {"temperature": False, "top_k": 40},
        {"temperature": True, "top_p": 0.9},
        {"temperature": False, "min_p": 0.1},
        {"temperature": True, "top_k": 40, "top_p": 0.9, "filter_apply_order": "joint"},
        {"temperature": False, "top_k": 40, "top_p": 0.9, "min_p": 0.05},
    ),
}


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("N", [pytest.param(1000, marks=pytest.mark.L0)] + [pytest.param(N, marks=pytest.mark.L1) for N in (64, 4097, 32000)])
def test_fingerprints_match_flashinfer(N):
    """The receipts are FlashInfer's: the class names and the joined fingerprints of the five truncated samplers and the
    kept-set log-probability, every form (order, temperature, filter set), and every dtype up to 4097 (bf16 beyond it:
    the long vocabularies take seconds per fingerprint)."""
    from test_batch_invariant_sampling_determinism import _flashinfer

    _, fi_bi = _flashinfer()
    dtypes = ("bf16", "f16", "f32") if N <= 4097 else ("bf16",)
    for op, forms in FP_FORMS.items():
        assert CL.class_name(op) == fi_bi.class_name(op)
        for dtype in dtypes:
            for kw in forms:
                assert CL.fingerprint(op, N=N, dtype=dtype, **kw) == fi_bi.fingerprint(op, N=N, dtype=dtype, **kw), (op, N, dtype, kw)
