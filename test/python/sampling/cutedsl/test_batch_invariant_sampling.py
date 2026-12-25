# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's tests/utils/test_batch_invariant_sampling.py (e9d1911de3dc).

"""``cudnn.ops.sampling.softmax_forward``, ``log_softmax_forward`` and ``log_probs_forward`` with
``batch_invariant=True``: the class ``lse.row`` (the row maximum and the sum of ``ex2.approx`` weights as fixed trees over
the vocabulary, the probabilities / token log-probabilities / log-sum-exp as fixed chains over them).

Device-free: the pinned fingerprints, every placement of the configuration space traces to the canonical trees, the
dispatcher's membership in the enumerated space and the keyword and device checks. On an SM100 / SM103 / SM107 device with
the CuTe DSL: bit equality with the exact CPU model of the specification (``sampling_reference.py``: the trees with
single-rounding CPU ops and the two MUFU primitives tabulated on the device; the Fractions evaluation of the symbolic spec
on short rows) for bf16 / f16 / fp32 logits, a few vocabularies (an odd one and a long one among them) and the three
temperature forms; configuration agreement over single-CTA, cluster and staged members; SM-count independence; the
batch-invariance guarantee itself (a row alone equals the row inside a batch, inside another batch, permuted, in
sub-batches); determinism including CUDA-graph replay and PDL; the shared dataflow of the three ops; masked / NaN /
infinite rows; views, 3-D inputs, M = 0 and the error contract. Every bitwise assertion is against the class's own
specification; the one closeness check against torch is a sanity tolerance, not a promise.

Inputs are drawn on the CPU (``torch.Generator``) and moved to the device, so every part sees the same values. The
replay / packing / golden / CUDA-graph / FlashInfer-parity suite is ``test_batch_invariant_sampling_determinism.py``.
"""

import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import cudnn
import sampling_reference as R
from cudnn._tupledict import TupleDict
from cudnn.quantize.batch_invariant import canon
from cudnn.sampling.batch_invariant import _support as support
from cudnn.sampling.batch_invariant import api as sapi
from cudnn.sampling.batch_invariant import classes
from cudnn.sampling.batch_invariant import schedule as C
from cudnn.sampling.batch_invariant import spec as S
from cudnn.sampling.batch_invariant._support import BatchInvariantUnsupportedError
from cudnn.sampling.batch_invariant.api import (
    CLASS,
    log_probs_batch_invariant,
    log_softmax_batch_invariant,
    lse_row,
    softmax_batch_invariant,
)

DT = [torch.bfloat16, torch.float16, torch.float32]
#: One block, a partial block (an odd vocabulary), a long odd vocabulary, a long one.
NS = [64, 1000, 4097, 32000]
N_BIG = 152064
SM_COUNTS = [148, 152, 204, 224]  # B200 / B300 (SM100 / SM103), Rubin (SM107) parts
#: The public ops' decline of any ``batch_invariant`` other than ``True`` (distinct from the class's other errors).
KEYWORD_DECLINE = "serves batch_invariant=True only"
_DT_NAMES = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}


def cells(dtypes, Ns, l0):
    """``(dtype, N)`` parameters with ids ``<N>-<dtype>``: level L0 for the cells in ``l0`` (one per code path), L1 for the
    rest of the sweep (each cell compiles its own kernels: tens per cell for the whole-space sweeps)."""
    return [pytest.param(dt, N, id=f"{N}-{_DT_NAMES[dt]}", marks=pytest.mark.L0 if (dt, N) in l0 else pytest.mark.L1) for N in Ns for dt in dtypes]


def logits(M, N, dtype, seed=0, scale=2.0**-10):
    """Rows that make reduction-order differences visible: magnitudes spread over about 40 binades (12 for f16) with
    random signs, near-cancelling pairs, exact +0 and -0, subnormals and a few outliers, scaled into a logits-like
    range (an exponent span of about 2^40 around 2^-10). Every value is finite."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    exp_span = 20.0 if dtype != torch.float16 else 6.0
    e = (torch.rand(M, N, generator=g) * 2 - 1) * exp_span
    mant = torch.rand(M, N, generator=g) + 1.0
    sign = torch.where(torch.rand(M, N, generator=g) < 0.5, -1.0, 1.0)
    x = sign * mant * torch.exp2(e)
    pairs = torch.rand(M, N // 2, generator=g) < 0.15
    idx = torch.arange(0, N - 1, 2)
    x[:, idx + 1] = torch.where(
        pairs,
        -x[:, idx] * (1 + 1e-3 * torch.randn(M, N // 2, generator=g)),
        x[:, idx + 1],
    )
    r = torch.rand(M, N, generator=g)
    outlier = 2.0**12 if dtype != torch.float16 else 2.0**4
    x = torch.where(r < 0.01, x * outlier, x)
    x = torch.where((r >= 0.01) & (r < 0.02), torch.zeros_like(x), x)
    x = torch.where((r >= 0.02) & (r < 0.03), -torch.zeros_like(x), x)
    x = torch.where((r >= 0.03) & (r < 0.035), x * 2.0**-130, x)
    x = (x.to(dtype).float() * scale).to(dtype)
    assert torch.isfinite(x).all()
    return x.cuda()


def uniform(M, lo, hi, seed, dtype=torch.float32):
    """``M`` values uniform in ``[lo, hi)`` drawn on the CPU (the same on every part), on the device."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.rand(M, generator=g, dtype=torch.float64) * (hi - lo) + lo).to(dtype).cuda()


def randint(hi, shape, seed):
    """int64 ids in ``[0, hi)`` drawn on the CPU, on the device."""
    return torch.randint(0, hi, shape, generator=torch.Generator(device="cpu").manual_seed(seed)).cuda()


def bits(t):
    t = t.detach().contiguous()
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def same(a, b) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(bits(a.cpu()), bits(b.cpu()))


def ids_for(x, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, x.shape[-1], x.shape[:-1], generator=g).cuda()


def softmax(x, temp=None, **kw):
    """``cudnn.ops.sampling.softmax_forward(..., batch_invariant=True)``: the ``probs`` tensor."""
    return cudnn.ops.sampling.softmax_forward(x, temp, batch_invariant=True, **kw)["probs"]


def log_softmax(x, temp=None, **kw):
    """``cudnn.ops.sampling.log_softmax_forward(..., batch_invariant=True)``: the ``log_probs`` row tensor."""
    return cudnn.ops.sampling.log_softmax_forward(x, temp, batch_invariant=True, **kw)["log_probs"]


def log_probs(x, ids, temp=None, *, return_lse=False, **kw):
    """``cudnn.ops.sampling.log_probs_forward(..., batch_invariant=True)``: ``log_probs``, or ``(log_probs, lse)``."""
    res = cudnn.ops.sampling.log_probs_forward(x, ids, temp, batch_invariant=True, return_lse=return_lse, **kw)
    return (res["log_probs"], res["lse"]) if return_lse else res["log_probs"]


def run_all(x, temp=None, ids=None, config=None, enable_pdl=None, full=False):
    """The public ops (``probs``, ``logp``, ``lse2``) and, with ``full``, the generic entry's row log-softmax
    (``logprobs``) and log-sum-exp (``lse``)."""
    if ids is None:
        ids = ids_for(x)
    out = {"probs": softmax(x, temp, enable_pdl=enable_pdl)}
    out["logp"], out["lse2"] = log_probs(x, ids, temp, return_lse=True, enable_pdl=enable_pdl)
    if config is not None:
        out["probs"] = softmax_batch_invariant(x, temp, enable_pdl, config=config)
        out["logp"], out["lse2"] = log_probs_batch_invariant(x, ids, temp, enable_pdl, return_lse=True, config=config)
    if full:
        pdl = bool(enable_pdl)
        out["logprobs"] = lse_row(S.LOG_SOFTMAX, x, temp, enable_pdl=pdl, config=config)["logprobs"]
        out["lse"] = lse_row(S.LSE, x, temp, enable_pdl=pdl, config=config)["lse"]
    return out


def check_ref(got, x, temp=None, ids=None, rows=None):
    """Every output equals the exact CPU model of the class, bit for bit."""
    if ids is None:
        ids = ids_for(x)
    ref = R.lse_reference(x, temp, ids, rows=rows)
    sel = (lambda t: t) if rows is None else (lambda t: t[list(rows)])
    for k, rk in (
        ("probs", "probs"),
        ("logp", "logp"),
        ("lse2", "lse"),
        ("logprobs", "logprobs"),
        ("lse", "lse"),
    ):
        if k in got:
            assert same(sel(got[k]), ref[rk]), f"{k} is not the canonical dataflow"


def _skip_without_the_kernel_module():
    """Tests that import the kernel module directly skip on a DSL below the floor (AGENTS.md Rule 7)."""
    pytest.importorskip("cutlass")
    from cudnn.frost.buffers import cutedsl_requirement_error
    from cudnn.quantize.batch_invariant.api import CUTEDSL_FLOOR

    err = cutedsl_requirement_error("batch-invariant sampling", floor=CUTEDSL_FLOOR)
    if err is not None:
        pytest.skip(err)


# ----------------------------------------------------------------------------------------------- device-free


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_fingerprints_are_pinned():
    """The receipts: one specification per (vocabulary, input dtype, temperature form); the three ops run one class;
    the hash is structural over the term DAG (``sterm.fingerprint_dag``). The pinned strings are FlashInfer's."""
    assert CLASS == "lse.row"
    assert classes.softmax_fingerprint(N=300, dtype="bf16", temperature=False) == "lse-row-89aa36214ccfeb63"
    assert classes.softmax_fingerprint(N=300, dtype=torch.bfloat16, temperature=True) == "lse-row-02dd3fe1ed41200e"
    assert classes.log_probs_fingerprint(N=300, dtype="f32", temperature=False) == "lse-row-209c8fa9070f30ed"
    assert classes.log_probs_fingerprint(N=300, dtype="bf16", temperature=False) == (classes.softmax_fingerprint(N=300, dtype="bf16", temperature=False))
    # the 16-bit log-softmax output member (log_softmax_forward(..., out_dtype=<the input dtype>)): its own receipt per
    # input format and temperature form; the fp32 row's receipt is the class fingerprint, unchanged; at f32 the conversion
    # is the identity and the receipt the plain one; another dtype is refused
    assert classes.log_softmax_fingerprint(N=300, dtype="bf16", temperature=False, out_dtype="bf16") == "lse-row-aaa8b78ac92ebc0f"
    assert classes.log_softmax_fingerprint(N=300, dtype=torch.float16, temperature=False, out_dtype=torch.float16) == "lse-row-743ba80ecd3dcd41"
    assert classes.log_softmax_fingerprint(N=300, dtype="bf16", temperature=True, out_dtype="bf16") == "lse-row-7c1eccd36b16bf4b"
    assert classes.log_softmax_fingerprint(N=300, dtype="bf16", temperature=False, out_dtype="f32") == classes.log_softmax_fingerprint(
        N=300, dtype="bf16", temperature=False
    )
    assert classes.log_softmax_fingerprint(N=300, dtype="f32", temperature=False, out_dtype="f32") == classes.softmax_fingerprint(
        N=300, dtype="f32", temperature=False
    )
    assert S.spec_fingerprint(300, "f32", logprobs_cvt=True) == S.spec_fingerprint(300, "f32")
    assert S.LOG_SOFTMAX_CVT.name == "lc" and S.LOG_SOFTMAX_CVT.row_output
    with pytest.raises(ValueError):
        classes.log_softmax_fingerprint(N=300, dtype="bf16", temperature=False, out_dtype="f16")
    with pytest.raises(ValueError):
        S.Mode(logprobs_cvt=True)
    assert S.spec_fingerprint(301, "bf16") != S.spec_fingerprint(300, "bf16")
    # the hash is linear in the term DAG: a production vocabulary is a receipt, not a cost
    assert classes.log_probs_fingerprint(N=32000, dtype="bf16", temperature=False) == "lse-row-c5477bcc11e0e90c"
    with pytest.raises(TypeError):
        classes.softmax_fingerprint(N=300)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("N", [8, 300, 4097])
def test_every_placement_traces_to_the_canonical_trees(N):
    """The engine coupling: every member of the configuration space (single-CTA, cluster and staged) executes the
    canonical maximum and sum trees in every unit (``canon.verify`` on the symbolic terms)."""
    sp = S.LSESpec(N)
    cfgs = C.lse_valid_configs(N, 2)
    assert cfgs
    for cfg in cfgs:
        pl = cfg.placement(N)
        canon.verify(canon.plan(sp.max_reduction(0), pl), sp.alg)
        canon.verify(canon.plan(sp.sum_reduction(0), pl), sp.alg)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_dispatcher_picks_are_members_of_the_space():
    """R3 membership: every configuration the closed-form dispatcher returns, for both regimes, both output kinds,
    both element widths and the SM counts of the SM100 / SM103 / SM107 parts, is a member of the enumerated space."""
    for N in (64, 1000, 4097, 32000, 152064, 65537, 262145):
        for eb in (2, 4):
            space = set(C.lse_valid_configs(N, eb))
            for M in (1, 4, 37, 256, 4096):
                for sm in SM_COUNTS:
                    for row_output in (True, False):
                        cfg = C.default_config(N, M, eb, sm, row_output)
                        assert cfg in space, (N, eb, M, sm, row_output, cfg.describe())


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_long_row_rule_picks_are_the_sweeps_and_constant_in_the_rows():
    """The throughput rule of the long rows (from ``TP_LONG_KP_MIN`` blocks of the padded tree), as properties that survive a
    retuning: every pick is a member of the space; one pick at every row count from the SM count up (a deployment compiles
    one kernel per (vocabulary, dtype, member)); both output kinds take the same pick, except that a two-pass member may
    take the narrow-vector member of the same cluster (its wave of rows fits L2) and, on aligned rows under
    ``TP_LONG_SCALAR_KP_MIN`` blocks, the earlier rules' pick, which is no re-reading cluster; rows under
    ``TP_LONG_KP_MIN`` blocks and the latency regime never get a re-reading cluster. That the picks are FlashInfer's is
    compared in the FlashInfer-parity test; the bits never depend on them."""
    for N in (49155, 65536, 128256, 151643, 151936, 262144, 262208, 262209, 524288):
        assert C.padded_blocks(N) >= C.TP_LONG_KP_MIN
        for eb in (2, 4):
            space = set(C.lse_valid_configs(N, eb))
            for sm in (148, 152, 204, 212, 224):
                pick = {}
                for ro in (True, False):
                    got = {C.default_config(N, M, eb, sm, ro) for M in (sm, 256, 1024, 4096, 16384) if M >= sm}
                    assert len(got) == 1, (N, eb, sm, ro, sorted(c.describe() for c in got))
                    pick[ro] = got.pop()
                    assert pick[ro] in space, (N, eb, sm, ro, pick[ro].describe())
                row, scalar = pick[True], pick[False]
                narrow = scalar.vec_elems == 1 and (scalar.threads_per_row, scalar.cluster, scalar.stage) == (row.threads_per_row, row.cluster, row.stage)
                earlier = (
                    C.max_vec_elems(N, eb) >= C.GROUP_NARROW_VEC
                    and C.padded_blocks(N) < C.TP_LONG_SCALAR_KP_MIN
                    and not (scalar.stage == "reread" and scalar.cluster > 1)
                )
                assert scalar == row or narrow or earlier, (N, eb, sm, row.describe(), scalar.describe())
    # rows under TP_LONG_KP_MIN blocks and the latency regime keep the earlier rules: no re-reading cluster is picked there
    for sm in (148, 212):
        for N in (4096, 8192, 32000, 32768):
            for eb in (2, 4):
                for M in (1, 8, 64, 147, sm, 4096):
                    c = C.default_config(N, M, eb, sm, True)
                    assert not (c.stage == "reread" and c.cluster > 1), (N, eb, M, sm, c.describe())
        for N in (128256, 151936, 151643):
            for M in (1, 8, 64, 147):
                c = C.default_config(N, M, 4, sm, True)
                assert not (c.stage == "reread" and c.cluster > 1), (N, M, sm, c.describe())
    assert C.default_config(151936, 64, 4, 148, True) == C.default_config(151936, 64, 4, 204, True)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("N", [4096, 4097, 19008])
def test_group_form_is_the_member_tree(N):
    """The re-reading members' group form: the member's placement with the thread's block factor split into (G, kpw / G) is
    a placement of the same trees, and the kernel's slicing of it -- one group's leaves through ``_grp_reduce``, the groups'
    partials through ``_grp_combine`` -- is the plan's own register-level result of every thread, node for node (a dead
    group's partial is absent here; the kernel publishes the combine's identity for it)."""
    _skip_without_the_kernel_module()
    from cudnn.sampling.batch_invariant.kernel import _grp_combine, _grp_reduce

    sp = S.LSESpec(N, temperature=True)
    rm, rs = sp.max_reduction(0), sp.sum_reduction(0)
    refs = {id(rm): rm.canonical(sp.alg), id(rs): rs.canonical(sp.alg)}
    seen = set()
    for eb in (2, 4):
        for cfg in C.lse_valid_configs(N, eb):
            for row_output in (True, False):
                G = C.group_blocks(cfg, N, eb, row_output)
                key = (cfg.threads_per_row, cfg.cluster, G)  # the grouped placement depends on nothing else
                if not G or key in seen:
                    continue
                seen.add(key)
                n = cfg.blocks_per_warp(N) // G
                plg = C.grouped_placement(cfg, N, G)
                for red in (rm, rs):
                    p = canon.plan(red, plg)
                    assert canon.verify(p, sp.alg) is refs[id(red)], (cfg.describe(), G)
                    n_reg = sum(1 for st in p.steps if st.level == "reg")
                    assert n_reg == 3 and all(st.level == "reg" for st in p.steps[:3])
                    for c in range(p.units["cta"]):
                        for w in range(p.units["warp"]):
                            for lane in (0, 31):
                                coords = {"cta": c, "warp": w, "lane": lane, "grid": 0}
                                st, start = canon.init_state(
                                    p,
                                    sp.alg,
                                    lambda k_, red=red, p=p, coords=coords: red.leaf(sp.alg, p.leaf_index(coords, k_)),
                                )
                                for i in range(start, n_reg):
                                    st = canon.apply_step(p, p.steps[i], st, None, sp.alg)
                                parts = [
                                    _grp_reduce(
                                        p,
                                        sp.alg,
                                        lambda k_, g=g, red=red, p=p, coords=coords: (
                                            red.leaf(
                                                sp.alg,
                                                p.leaf_index(coords, (k_[0], k_[1], g)),
                                            )
                                        ),
                                        G,
                                    )
                                    for g in range(n)
                                ]
                                assert _grp_combine(p, sp.alg, parts, n) is st[p.final_key], (cfg.describe(), G, c, w, lane)
    assert seen


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_group_blocks_live_ctas_and_mixed_width_pieces():
    """The group size is a function of the member (and the element size / pass count), at most half the thread's share; a
    cluster's live CTAs are those that own a block inside N -- more than half the cluster, every dropped CTA owns padding
    only; the mixed-width pieces tile the thread's run with aligned powers of two, as few as the alignment class allows."""
    for N in (4096, 4097, 19008, 32000, 49155, 128256, 151643, 151936, 262144):
        for eb in (2, 4):
            for cfg in C.lse_valid_configs(N, eb):
                kpw = cfg.blocks_per_warp(N)
                for row_output in (True, False):
                    G = C.group_blocks(cfg, N, eb, row_output)
                    assert G == 0 or (cfg.stage == "reread" and kpw % G == 0 and kpw // G >= 2 and G & (G - 1) == 0), (
                        cfg.describe(),
                        G,
                    )
                    assert (G != 0) == (cfg.stage == "reread" and kpw >= C.GROUP_MIN_BLOCKS), cfg.describe()
                if cfg.cluster > 1:
                    live = cfg.live_ctas(N)
                    assert cfg.cluster // 2 < live <= cfg.cluster, (cfg.describe(), N, live)
                    assert all(min(cfg.owned_blocks(N, 0, c)) >= C.num_blocks(N) for c in range(live, cfg.cluster))
                    assert min(cfg.owned_blocks(N, 0, live - 1)) < C.num_blocks(N)
        if N >= 19008:  # the re-reading cluster members are in the space of every long row
            assert any(c.stage == "reread" and c.cluster in C.CLUSTERS for c in C.lse_valid_configs(N, 4)), N
    # the two-pass cluster members take 16 loads per group (8 blocks of 4-element vectors, 16 of 8-element ones), the
    # narrow-vector members 8 blocks; the re-reading cluster members also exist at vector width 1 (within the bound on a
    # thread's loads per pass)
    assert C.group_blocks(C.LSEConfig(128, 1, 8, "reread", 8), 151936, 2, False) == 16
    assert C.group_blocks(C.LSEConfig(128, 1, 4, "reread", 8), 151936, 4, False) == 8
    assert C.group_blocks(C.LSEConfig(128, 1, 1, "reread", 8), 151936, 4, False) == 8
    for N, eb in ((151936, 4), (151936, 2), (128256, 4)):
        rrc = [c for c in C.lse_valid_configs(N, eb) if c.stage == "reread" and c.cluster > 1]
        narrow = {(c.threads_per_row, c.cluster) for c in rrc if c.vec_elems == 1}
        assert narrow and narrow <= {(c.threads_per_row, c.cluster) for c in rrc if c.vec_elems > 1}, (N, eb)
        assert (128, 8) in narrow, (N, eb)
    assert C.LSEConfig(128, 1, 4, "reread", 4) not in C.lse_valid_configs(128256, 2)  # no half-vector re-reading clusters
    assert C.LSEConfig(128, 1, 2, "reread", 8) not in C.lse_valid_configs(128256, 4)
    assert C.MIX_MAX == C.GROUP_NARROW_VEC == 4
    for a in range(C.MIX_MAX):
        ps = C.mix_pieces(a)
        assert [o for o, _ in ps] == [sum(n for _, n in ps[:i]) for i in range(len(ps))] and sum(n for _, n in ps) == C.V
        for o, n in ps:
            assert n in (1, 2, 4) and (a + o) % n == 0
            assert n == C.MIX_MAX or (a + o) % (2 * n) or o + 2 * n > C.V  # no larger aligned piece fits there
    assert [len(C.mix_pieces(a)) for a in range(4)] == [2, 4, 3, 4]


def _every_valid_config(N, eb):
    """Every configuration ``validate`` admits -- what ``config=`` can reach. The enumerated space is a subset of it: it
    leaves out, e.g., the re-reading members of fewer than REREAD_MIN_ELEMS elements per thread."""
    out = []
    for T in C.THREADS:
        for rows in (1, 2, 4):
            for vec in (1, 2, 4, 8):
                for stage in ("regs", "reread", "smem"):
                    for cl in (1,) + C.CLUSTERS:
                        cfg = C.LSEConfig(T, rows, vec, stage, cl)
                        if vec <= C.max_vec_elems(N, eb) and cfg.is_valid(N) and (stage != "smem" or cfg.smem_stage_ok(N, eb)):
                            out.append(cfg)
    return out


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_group_form_of_configs_outside_the_enumerated_space():
    """The group table over every VALID configuration, not only the enumerated ones: a re-reading config whose thread share
    is two blocks -- valid, outside the enumerated space, reached by ``config=`` -- must keep the plain form (a group of
    one block is a radix-one factor the placement drops; its kernel failed to trace). The table never returns 1, and every
    group form it returns is a placement that verifies against the canonical trees."""
    pytest.importorskip("cutlass")
    cfg = C.LSEConfig(32, 1, 4, "reread")  # fp32, N = 512: a share of two blocks
    assert cfg.is_valid(512) and cfg not in C.lse_valid_configs(512, 4)
    assert cfg.blocks_per_warp(512) == 2
    assert C.group_blocks(cfg, 512, 4, True) == 0 and C.group_blocks(cfg, 512, 4, False) == 0
    with pytest.raises(ValueError):
        C.grouped_placement(cfg, 512, 1)
    seen, small = set(), 0
    for N in (512, 600, 1000, 1024, 1300, 2048, 4097):
        sp = S.LSESpec(N, temperature=True)
        rm, rs = sp.max_reduction(0), sp.sum_reduction(0)
        refs = {id(rm): rm.canonical(sp.alg), id(rs): rs.canonical(sp.alg)}
        for eb in (2, 4):
            every = _every_valid_config(N, eb)
            assert set(C.lse_valid_configs(N, eb)) <= set(every)
            for cfg in every:
                kpw = cfg.blocks_per_warp(N)
                for row_output in (True, False):
                    G = C.group_blocks(cfg, N, eb, row_output)
                    assert (G != 0) == (cfg.stage == "reread" and kpw >= C.GROUP_MIN_BLOCKS), (
                        cfg.describe(),
                        N,
                        G,
                    )
                    if not G:
                        small += cfg.stage == "reread"
                        continue
                    assert G >= 2 and G & (G - 1) == 0 and kpw % G == 0 and kpw // G >= 2
                    key = (N, cfg.threads_per_row, cfg.rows_per_cta, cfg.cluster, G)
                    if key in seen:
                        continue
                    seen.add(key)
                    plg = C.grouped_placement(cfg, N, G)
                    for red in (rm, rs):
                        p = canon.plan(red, plg)
                        assert canon.verify(p, sp.alg) is refs[id(red)], (cfg.describe(), N, G)
                        assert [st.level for st in p.steps[:3]] == ["reg"] * 3
                        assert p.steps[1].radix == G
    assert seen and small


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_max_threads_bounds_every_member_of_the_lse_space():
    """``lse_valid_configs(max_threads=)`` bounds every member it returns -- the re-reading cluster members too."""
    for N in (4097, 32000, 151936):
        for eb in (2, 4):
            full = C.lse_valid_configs(N, eb)
            for cap in (64, 128, 256, 512, 1024):
                got = C.lse_valid_configs(N, eb, max_threads=cap)
                assert got == [c for c in full if c.num_threads <= cap], (N, eb, cap)
    assert any(c.num_threads == 512 and c.stage == "reread" and c.cluster > 1 for c in C.lse_valid_configs(151936, 4))
    assert not any(c.num_threads > 256 for c in C.lse_valid_configs(151936, 4, max_threads=256))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_b200_odd_rows_under_the_long_row_rule():
    """The B200 class's odd rows from ``B200_V1_KP_MIN`` blocks up to the long-row rule (8193 .. 32768 elements) take its own
    pick: a member of the space, one pick at every row count from the SM count up and for both output kinds; shorter odd
    vocabularies (1025 .. 8191) keep the general rule -- the Rubin class's pick."""
    for sm in (148, 152):
        assert sm < C.B200_FAMILY_SM_MAX
        for eb in (2, 4):
            for N in (8193, 10001, 12289, 16383, 16385, 19011, 30523, 32001, 32767):
                assert C.max_vec_elems(N, eb) == 1 and C.B200_V1_KP_MIN <= C.padded_blocks(N) < C.TP_LONG_KP_MIN
                picks = {C.default_config(N, M, eb, sm, ro) for M in (sm, 256, 1024, 4096, 16384) if M >= sm for ro in (True, False)}
                assert len(picks) == 1 and picks <= set(C.lse_valid_configs(N, eb)), (N, eb, sm, sorted(c.describe() for c in picks))
            for N in (1001, 1025, 2049, 4097, 8191):
                assert C.padded_blocks(N) < C.B200_V1_KP_MIN
                for M in (256, 4096):
                    for ro in (True, False):
                        assert C.default_config(N, M, eb, sm, ro) == C.default_config(N, M, eb, 204, ro), (N, M, eb, sm, ro)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_shared_default_config_is_the_rule_without_the_lse_only_rules():
    """``shared_default_config`` -- the pick another kernel's dispatcher may borrow -- is ``default_config`` without the
    lse-only rules: always a member of the shared space, equal to ``default_config`` in the latency regime (which those
    rules do not touch) and wherever no lse-only rule applies (the Rubin class's rows under ``TP_LONG_KP_MIN`` blocks), and
    from the SM count up one pick per (vocabulary, element size, output kind) on both part classes (it has no part rule).
    Where the long-row rule picks a re-reading cluster, that pick is not a member of the shared space."""
    for sm in (148, 204):
        for N in (1000, 4097, 32000, 49155, 128256, 151643, 151936, 262144, 1000000):
            for eb in (2, 4):
                shared = set(C.all_valid_configs(N, eb))
                for M in (1, 8, 64, sm - 1, sm, 1024, 4096):
                    for ro in (True, False):
                        c = C.shared_default_config(N, M, eb, sm, ro)
                        assert c in shared, (N, M, eb, sm, ro, c.describe())
                        if sm > M or (sm >= C.B200_FAMILY_SM_MAX and C.padded_blocks(N) < C.TP_LONG_KP_MIN):
                            assert c == C.default_config(N, M, eb, sm, ro), (N, M, eb, sm, ro)
    for N in (49155, 65536, 128256, 151643, 151936, 262144):
        for eb in (2, 4):
            for ro in (True, False):
                got = {C.shared_default_config(N, M, eb, sm, ro) for sm in (148, 204) for M in (sm, 1024, 4096)}
                assert len(got) == 1, (N, eb, ro, sorted(c.describe() for c in got))
    lse = C.default_config(151936, 4096, 4, 148, True)
    assert lse.stage == "reread" and lse.cluster > 1
    assert lse not in set(C.all_valid_configs(151936, 4)) and lse in set(C.lse_valid_configs(151936, 4))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_unsupported_inputs_raise_before_any_kernel():
    """A CPU tensor is outside the class (the error names it); the public ops serve ``batch_invariant=True`` only: any
    other value, the default included, raises first, before the device check. More rows than one launch covers are
    outside the class: the kernel launches ``ceil(M / rows per CTA)`` row groups of its launched cluster along grid X,
    with no grid-stride loop, and CUDA's grid X stops at ``2^31 - 1`` (checked on the host, no tensor of that many
    rows)."""
    x = torch.zeros(4, 64, dtype=torch.bfloat16)
    ids = torch.zeros(4, dtype=torch.int64)
    with pytest.raises(BatchInvariantUnsupportedError, match="lse.row"):
        softmax_batch_invariant(x)
    with pytest.raises(BatchInvariantUnsupportedError, match="lse.row"):
        log_probs_batch_invariant(x, ids)
    with pytest.raises(BatchInvariantUnsupportedError, match="lse.row"):
        log_softmax_batch_invariant(x)
    for kw in ({}, {"batch_invariant": False}, {"batch_invariant": None}, {"batch_invariant": 1}, {"batch_invariant": "True"}):
        with pytest.raises(BatchInvariantUnsupportedError, match=KEYWORD_DECLINE):
            cudnn.ops.sampling.softmax_forward(x, **kw)
        with pytest.raises(BatchInvariantUnsupportedError, match=KEYWORD_DECLINE):
            cudnn.ops.sampling.log_softmax_forward(x, **kw)
        with pytest.raises(BatchInvariantUnsupportedError, match=KEYWORD_DECLINE):
            cudnn.ops.sampling.log_probs_forward(x, ids, **kw)
    with pytest.raises(BatchInvariantUnsupportedError, match="lse.row"):
        cudnn.ops.sampling.softmax_forward(x, batch_invariant=True)
    with pytest.raises(BatchInvariantUnsupportedError, match="lse.row"):
        cudnn.ops.sampling.log_softmax_forward(x, batch_invariant=True)
    with pytest.raises(BatchInvariantUnsupportedError, match="lse.row"):
        cudnn.ops.sampling.log_probs_forward(x, ids, batch_invariant=True)
    with pytest.raises(BatchInvariantUnsupportedError, match=r"2\^31 - 1"):
        sapi.check_launch_grid(C.parse_config("T32_R1_V1"), 2**32 + 1, 1)  # the review's case: the N = 1 plan it reported
    # explicit members, so that a tuning change cannot move the cases; launched: the CTAs of one row group along grid X
    for desc, N, launched in (
        ("T32_R1_V1", 1, 1),  # one row per CTA
        ("T32_R2_V4", 64, 1),  # two rows per CTA
        ("T32_R1_V1_C2", 4097, 2),  # a register cluster of two CTAs
        ("T128_R1_V8_RR_C8", 151936, 5),  # a re-reading cluster: 5 of its 8 CTAs own a block of the row
    ):
        cfg = C.parse_config(desc)
        cfg.validate(N, 2)
        top = (2**31 - 1) // launched * cfg.rows_per_cta  # the most rows one launch covers
        sapi.check_launch_grid(cfg, top, N)
        with pytest.raises(BatchInvariantUnsupportedError, match=r"2\^31 - 1"):
            sapi.check_launch_grid(cfg, top + 1, N)


@pytest.fixture
def fresh_gate():
    """The gate's cache of passed checks, emptied around a test that patches what the gate reads."""
    support._check_device_cached.cache_clear()
    yield
    support._check_device_cached.cache_clear()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_gate_caches_a_passing_check_and_never_a_failing_one(fresh_gate, monkeypatch):
    """The device and DSL gate is cached per (CUDA ordinal, class, archs) once it passes -- neither the part nor the installed
    CuTe DSL changes within a process -- and never when it fails: a failing check raises again on the next call. A GPU the
    DSL does not build for in this process (device 0 has another architecture and ``CUTE_DSL_ARCH`` does not name this
    GPU's target) is declined with ``NotImplementedError`` naming the class, the device and the DSL's reason."""
    calls = []
    monkeypatch.setattr(support, "_check_device", lambda device, cls, archs: calls.append(("arch", device.index, cls)))
    monkeypatch.setattr(support, "_require_cutedsl", lambda what, device: calls.append(("dsl", device.index)))
    monkeypatch.setattr(support, "_dsl_target_error", lambda index: calls.append(("target", index)))
    archs = sapi.LSE_ROW_ARCHS
    for _ in range(3):
        support.check_device(torch.device("cuda", 0), CLASS, archs)
    assert calls == [("arch", 0, CLASS), ("dsl", 0), ("target", 0)]
    support.check_device(torch.device("cuda", 1), CLASS, archs)  # another ordinal, another class: their own checks
    support.check_device(torch.device("cuda", 0), "other.class", archs)
    assert len(calls) == 9

    def old_dsl(what, device):
        calls.append(("dsl", device.index))
        raise ImportError("the installed CuTe DSL 4.7.0 is below 4.8.0")

    monkeypatch.setattr(support, "_require_cutedsl", old_dsl)
    for n in (1, 2):
        with pytest.raises(ImportError, match=r"4\.8\.0"):
            support.check_device(torch.device("cuda", 2), CLASS, archs)
        assert calls[-1] == ("dsl", 2) and len(calls) == 9 + 2 * n
    monkeypatch.setattr(support, "_require_cutedsl", lambda what, device: None)
    reason = "CuTe DSL compiles for CUDA device 0 ((9, 0)), not for the current device 3 ((10, 0)); set CUTE_DSL_ARCH"
    monkeypatch.setattr(support, "_dsl_target_error", lambda index: reason)
    for _ in range(2):
        with pytest.raises(NotImplementedError) as declined:
            support.check_device(torch.device("cuda", 3), CLASS, archs)
        assert "`lse.row`" in str(declined.value) and "cuda:3" in str(declined.value) and reason in str(declined.value)
    monkeypatch.setattr(support, "_dsl_target_error", lambda index: None)
    support.check_device(torch.device("cuda", 3), CLASS, archs)  # passes once the reason is gone


# ----------------------------------------------------------------------------------------------- on the device


@pytest.mark.L0
def test_gate_runs_once_per_public_call(sampling_device, monkeypatch):
    """Each public call runs the device and DSL gate once: the class entry's, not once per layer of the call."""
    runs = []
    gate = sapi.check_device
    monkeypatch.setattr(sapi, "check_device", lambda *a, **k: (runs.append(a[1]), gate(*a, **k))[1])
    x = logits(2, 1000, torch.bfloat16)
    ids = ids_for(x)
    for call in (
        lambda: softmax(x),
        lambda: softmax(x, 0.7, out_dtype=torch.float32),
        lambda: log_softmax(x, 0.7),
        lambda: log_softmax(x, out_dtype=torch.bfloat16),
        lambda: log_probs(x, ids),
        lambda: log_probs(x, ids, 0.7, return_lse=True),
    ):
        runs.clear()
        call()
        assert runs == [CLASS], runs


@pytest.mark.L0
def test_a_gpu_the_dsl_does_not_build_for_is_declined_before_the_kernel_import():
    """A host whose CUDA device 0 has another architecture: the CuTe DSL builds for device 0 unless ``CUTE_DSL_ARCH``
    names the target, so the ops decline a supported GPU at a nonzero ordinal with ``NotImplementedError`` naming the
    class, the device and the DSL's reason, before the kernel module is imported (a fresh process without
    ``CUTE_DSL_ARCH``); with ``CUTE_DSL_ARCH`` naming that GPU's target they run (another fresh process)."""
    skip = "needs a supported GPU at a nonzero visible ordinal behind a GPU of another architecture"
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip(skip)
    ccs = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    target = next((i for i in range(1, len(ccs)) if ccs[i] in sapi.LSE_ROW_ARCHS and ccs[i] != ccs[0]), None)
    if target is None:
        pytest.skip(skip)
    major, minor = ccs[target]
    pkg_root = str(Path(cudnn.__file__).resolve().parents[1])
    src_cudnn = str(Path(__file__).resolve().parents[4] / "python" / "cudnn")
    probe = """
import importlib, os, pkgutil, sys
pkg_root, src_cudnn, index, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, pkg_root)
for m in pkgutil.iter_modules():
    if m.name.startswith("__editable___nvidia_cudnn_frontend_"):
        importlib.import_module(m.name).MAPPING["cudnn"] = os.path.join(pkg_root, "cudnn")

import pytest, torch, cudnn
if os.path.isdir(src_cudnn) and src_cudnn not in cudnn.__path__:
    cudnn.__path__.insert(0, src_cudnn)
import cudnn.ops

g = torch.Generator().manual_seed(0)
x = torch.randn(3, 1000, generator=g).to(torch.bfloat16).to(f"cuda:{index}")
ids = torch.randint(0, 1000, (3,), generator=g).to(f"cuda:{index}")
calls = (
    lambda: cudnn.ops.sampling.softmax_forward(x, batch_invariant=True)["probs"],
    lambda: cudnn.ops.sampling.log_softmax_forward(x, 0.7, batch_invariant=True)["log_probs"],
    lambda: cudnn.ops.sampling.log_probs_forward(x, ids, batch_invariant=True, return_lse=True)["lse"],
)
if mode == "decline":
    for call in calls:
        with pytest.raises(NotImplementedError, match="CUTE_DSL_ARCH") as declined:
            call()
        assert "`lse.row`" in str(declined.value) and f"cuda:{index}" in str(declined.value), str(declined.value)
    assert "cudnn.sampling.batch_invariant.kernel" not in sys.modules
else:
    for call in calls:
        assert bool(torch.isfinite(call()).all())
"""
    env = {k: v for k, v in os.environ.items() if k != "CUTE_DSL_ARCH"}
    for mode in ("decline", "run"):
        if mode == "run":
            env["CUTE_DSL_ARCH"] = f"sm_{major}{minor}a"
        run = subprocess.run([sys.executable, "-c", probe, pkg_root, src_cudnn, str(target), mode], env=env, capture_output=True, text=True, timeout=900)
        assert run.returncode == 0, f"{mode} failed:\nstdout={run.stdout}\nstderr={run.stderr}"


@pytest.mark.L0
@pytest.mark.parametrize("dtype", DT, ids=["bf16", "f16", "f32"])
@pytest.mark.parametrize("N", NS)
def test_matches_exact_model(sampling_device, dtype, N):
    """Every output of the ops equals the exact CPU model of the class, under the three temperature forms."""
    x = logits(4, N, dtype)
    ids = ids_for(x)
    full = (dtype, N) in ((torch.bfloat16, 1000), (torch.float32, 64))
    check_ref(run_all(x, ids=ids, full=full), x, ids=ids)
    check_ref(run_all(x, 0.37, ids, full=full), x, 0.37, ids)
    temps = uniform(4, 0.25, 1.75, seed=11, dtype=dtype)
    check_ref(run_all(x, temps, ids, full=full), x, temps, ids)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", DT, ids=["bf16", "f16", "f32"])
@pytest.mark.parametrize("N", [64, 300])
def test_symbolic_oracle(sampling_device, dtype, N):
    """The vectorised exact model equals the Fractions evaluation of the symbolic spec, and so does the device."""
    x = logits(3, N, dtype)
    ids = torch.tensor([0, N - 1, N // 2], device="cuda")
    temps = torch.tensor([1.0, 0.5, 1.7], device="cuda")
    for temp in (None, temps):
        ex = R.exact_rows(x, temp, rows=range(3), token_ids=ids)
        ref = R.lse_reference(x, temp, ids)
        got = run_all(x, temp, ids)
        for k in ("probs", "logprobs", "logprobs_cvt", "lse", "logp", "m", "s"):
            assert same(ref[k], ex[k]), f"vectorised model {k} != symbolic spec"
        assert same(got["probs"], ex["probs"]) and same(got["logp"], ex["logp"])
        assert same(got["lse2"], ex["lse"])
        if dtype != torch.float32:  # the 16-bit log-softmax output member against the symbolic spec
            lp16 = log_softmax(x, temp, out_dtype=dtype)
            assert same(lp16, ex["logprobs_cvt"]), "GPU logprobs_cvt != symbolic spec"


def _config_sample(N, dtype):
    """The whole space for bf16 at one vocabulary; elsewhere one member of each kind the vocabulary's space has -- (register,
    re-read, staged) x (single CTA, cluster) -- so a kind is never skipped because a particular cluster size is missing
    (N = 4097 has re-reading clusters of 2 CTAs only)."""
    cfgs = C.lse_valid_configs(N, dtype.itemsize)
    if dtype == torch.bfloat16 and N == 1000:
        return cfgs
    out = {}
    for c in cfgs:
        out.setdefault((c.stage, c.cluster > 1), c)
    assert set(out) == {(c.stage, c.cluster > 1) for c in cfgs}
    return list(out.values())


@pytest.mark.parametrize(
    "dtype,N",
    cells(DT, [1000, 4097], l0={(torch.float16, 1000), (torch.float32, 1000), (torch.bfloat16, 4097), (torch.float16, 4097), (torch.float32, 4097)}),
)
def test_configuration_agreement(sampling_device, dtype, N):
    """R3: every configuration gives the bits of the dispatcher's pick, for the softmax row and the token log-probabilities."""
    x = logits(37, N, dtype)
    ids = ids_for(x)
    temps = uniform(37, 0.25, 1.75, seed=12)
    ref = run_all(x, temps, ids)
    cfgs = _config_sample(N, dtype)
    assert cfgs
    for cfg in cfgs:
        got = run_all(x, temps, ids, config=cfg)
        for k in ref:
            assert same(got[k], ref[k]), f"{k}: config {cfg.describe()} differs (N={N})"


#: The re-reading members' forms: an aligned vocabulary, an odd one in the upper half of its bucket (rows of all four
#: alignment classes; dead groups and, in the clusters, CTAs that are not launched) and one with N = 2 mod 4 (two classes).
GROUP_NS = [32000, 19011, 19010]


def _reread_members(N, dtype):
    """A register-kept single-CTA member (the reference) and every re-reading member at one row per CTA -- single-CTA and
    cluster -- plus the 128-thread ones at two rows per CTA (tail rows)."""
    cfgs = C.lse_valid_configs(N, dtype.itemsize)
    ref = next(c for c in cfgs if c.stage == "regs" and c.cluster == 1)
    rr = [c for c in cfgs if c.stage == "reread" and (c.rows_per_cta == 1 or (c.rows_per_cta == 2 and c.threads_per_row == 128))]
    return ref, rr


@pytest.mark.parametrize("dtype,N", cells([torch.float32, torch.bfloat16], GROUP_NS, l0={(torch.float32, 19011)}))
def test_group_and_mixed_width_forms(sampling_device, dtype, N):
    """The re-reading members' group form -- full groups unpredicated, the boundary group predicated, dead groups skipped;
    the narrow-vector members' aligned pieces by the row's alignment class; the clusters' live CTAs -- against a
    register-kept member and the exact model: every output, bit for bit. Thirteen rows: every class occurs, and the two-row
    CTAs end in a tail row. Then views whose rows start at other addresses (the classes shift; the input and output rows
    differ in class, the one-element form of pass 3)."""
    ref, rr = _reread_members(N, dtype)
    assert rr and any(c.cluster > 1 for c in rr) and any(c.cluster == 1 for c in rr)
    M = 13
    x = logits(M, N, dtype, seed=3)
    ids = ids_for(x)
    temps = uniform(M, 0.25, 1.75, seed=13)

    def outs(c, xx):
        o = [
            softmax_batch_invariant(xx, temps, config=c),
            log_softmax_batch_invariant(xx, temps, config=c),
        ]
        o += list(log_probs_batch_invariant(xx, ids, temps, return_lse=True, config=c))
        if dtype != torch.float32:
            o.append(log_softmax_batch_invariant(xx, temps, out_dtype=dtype, config=c))
        return o

    want = outs(ref, x)
    model = R.lse_reference(x, temps, ids)
    assert same(want[0], model["probs"]) and same(want[1], model["logprobs"]) and same(want[2], model["logp"])
    for c in rr:
        got = outs(c, x)
        assert all(same(a, b) for a, b in zip(got, want, strict=True)), f"{c.describe()} differs from {ref.describe()} (N={N}, {dtype})"
    for off in (1, 2, 3):
        base = torch.full((M, N + 8), float("nan"), dtype=dtype, device="cuda")
        base[:, off : off + N] = x
        xv = base[:, off : off + N]
        for c in rr[off::4]:
            got = outs(c, xv)
            assert all(same(a, b) for a, b in zip(got, want, strict=True)), f"{c.describe()} differs on a view at column offset {off} (N={N}, {dtype})"


#: Trainer vocabularies whose fp32 throughput picks are re-reading clusters: an odd one (one-element vectors, 593 blocks:
#: five live CTAs of eight), an aligned one (594 blocks: five of eight, ten of sixteen) and one a block past a power of
#: two (1025 blocks: nine live CTAs of sixteen).
TRAINER_NS = [151643, 151936, 262208]


@pytest.mark.L0
@pytest.mark.parametrize("N", TRAINER_NS)
def test_dispatched_trainer_shape_cluster_picks(sampling_device, N):
    """The dispatcher's fp32 picks at trainer shapes -- thousands of rows, both output kinds, the SM counts of a B200 /
    B300 (148) and of a Rubin part (204): re-reading clusters that launch only their live CTAs -- run on five rows (an
    odd vocabulary's four alignment classes) against a register-kept member and the exact model, every output bit for
    bit; then through the dispatcher's own path at 256 rows with each SM count (several waves of the launched grid)."""
    dtype, eb = torch.float32, 4
    picks = {C.default_config(N, M, eb, sm, ro) for sm in (148, 204) for M in (1024, 4096) for ro in (True, False)}
    assert all(c.stage == "reread" and c.cluster > 1 for c in picks), [c.describe() for c in picks]
    assert all(c.live_ctas(N) < c.cluster for c in picks)
    ref = next(c for c in C.lse_valid_configs(N, eb) if c.stage == "regs")
    M = 5
    x = logits(M, N, dtype, seed=5)
    ids = ids_for(x)
    temps = uniform(M, 0.25, 1.75, seed=14)

    def outs(xx, ii, tt, **kw):
        return [
            softmax_batch_invariant(xx, tt, **kw),
            *log_probs_batch_invariant(xx, ii, tt, return_lse=True, **kw),
        ]

    want = outs(x, ids, temps, config=ref)
    model = R.lse_reference(x, temps, ids)
    assert same(want[0], model["probs"]) and same(want[1], model["logp"]) and same(want[2], model["lse"])
    for c in sorted(picks, key=lambda c: c.describe()):
        got = outs(x, ids, temps, config=c)
        assert all(same(a, b) for a, b in zip(got, want, strict=True)), f"{c.describe()} differs from {ref.describe()} (N={N})"
    rows = 256
    rep = -(-rows // M)
    xb = x.repeat(rep, 1)[:rows].contiguous()
    idb, tb = ids.repeat(rep)[:rows], temps.repeat(rep)[:rows]
    wantb = [w.repeat(rep, *([1] * (w.dim() - 1)))[:rows] for w in want]
    for sm in (148, 204):
        assert C.default_config(N, rows, eb, sm, True) in picks
        assert C.default_config(N, rows, eb, sm, False) in picks
        got = outs(xb, idb, tb, sm_count=sm)
        assert all(same(a, b) for a, b in zip(got, wantb, strict=True)), f"the dispatched path at {rows} rows differs (N={N}, sm_count={sm})"


#: Vocabularies whose valid re-reading configs include thread shares of 2 and 4 blocks -- OUTSIDE the enumerated space (a
#: member needs REREAD_MIN_ELEMS = 64 elements = 8 blocks per thread), reached by ``config=`` only.
SMALL_SHARE_NS = [512, 600, 1024, 1300, 4097]


def _small_share_reread(N, dtype):
    """Every valid re-reading config at one row per CTA whose thread share is 2 or 4 blocks and that the enumerated space
    leaves out: single-CTA and cluster, at the row's widest vector and at vector width 1."""
    eb = dtype.itemsize
    space = set(C.lse_valid_configs(N, eb))
    out = []
    for T in C.THREADS:
        for cl in (1,) + C.CLUSTERS:
            for vec in sorted({C.max_vec_elems(N, eb), 1}):
                c = C.LSEConfig(T, 1, vec, "reread", cl)
                if c.is_valid(N) and c not in space and c.blocks_per_warp(N) in (2, 4):
                    out.append(c)
    return out


@pytest.mark.L1
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["f32", "bf16"])
def test_reread_configs_outside_the_enumerated_space(sampling_device, dtype):
    """Valid re-reading configs the enumerated space leaves out -- thread shares of 2 and 4 blocks, reached by ``config=``
    only -- against the dispatcher's pick and the exact model, bit for bit. A two-block share runs the plain form, a
    four-block share the group form with two groups of two; the clusters among them include ones whose last CTAs are not
    launched."""
    plain = grouped = dead = 0
    for N in SMALL_SHARE_NS:
        cfgs = _small_share_reread(N, dtype)
        assert cfgs, N
        M = 13
        x = logits(M, N, dtype, seed=5)
        ids = ids_for(x)
        temps = uniform(M, 0.25, 1.75, seed=15)

        def outs(c, x=x, ids=ids, temps=temps):
            o = [
                softmax_batch_invariant(x, temps, config=c),
                log_softmax_batch_invariant(x, temps, config=c),
            ]
            o += list(log_probs_batch_invariant(x, ids, temps, return_lse=True, config=c))
            if dtype != torch.float32:
                o.append(log_softmax_batch_invariant(x, temps, out_dtype=dtype, config=c))
            return o

        want = outs(None)
        model = R.lse_reference(x, temps, ids)
        assert same(want[0], model["probs"]) and same(want[1], model["logprobs"]) and same(want[2], model["logp"])
        for c in cfgs:
            G = C.group_blocks(c, N, dtype.itemsize, True)
            assert G in (0, 2), (c.describe(), N, G)
            plain += G == 0
            grouped += G == 2
            dead += c.cluster > 1 and c.live_ctas(N) < c.cluster
            got = outs(c)
            assert all(same(a, b) for a, b in zip(got, want, strict=True)), f"{c.describe()} differs from the dispatcher's pick (N={N}, {dtype})"
    assert plain and grouped and dead


@pytest.mark.L0
def test_sm_count_independence(sampling_device):
    """The dispatcher's pick depends on the SM count; the bits do not."""
    x = logits(37, 4097, torch.bfloat16)
    ids = ids_for(x)
    ref = softmax_batch_invariant(x), log_probs_batch_invariant(x, ids, 0.9)
    picks = set()
    for sm in SM_COUNTS:
        picks.add(C.default_config(4097, 37, 2, sm).describe())
        assert same(softmax_batch_invariant(x, sm_count=sm), ref[0])
        assert same(log_probs_batch_invariant(x, ids, 0.9, sm_count=sm), ref[1])
    x = logits(512, 32000, torch.bfloat16, seed=3)
    ref = softmax_batch_invariant(x)
    for sm in SM_COUNTS:
        assert same(softmax_batch_invariant(x, sm_count=sm), ref)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", DT, ids=["bf16", "f16", "f32"])
@pytest.mark.parametrize("N", NS)
def test_batch_invariance(sampling_device, dtype, N):
    """R2: a row alone equals the row inside a batch of 64 and inside another batch of 13, every output."""
    xb = logits(64, N, dtype)
    ids = ids_for(xb)
    full = run_all(xb, ids=ids)
    for i in (0, 17, 63):
        one = run_all(xb[i : i + 1].clone(), ids=ids[i : i + 1])
        for k in full:
            assert same(one[k][0], full[k][i]), f"{k}: row {i} differs between M=1 and M=64"
    xo = logits(13, N, dtype, seed=5)
    xo[4] = xb[17]
    io = ids_for(xo, seed=7)
    io[4] = ids[17]
    other = run_all(xo, ids=io)
    for k in full:
        assert same(other[k][4], full[k][17]), f"{k}: row differs in another batch"


@pytest.mark.L0
def test_permutation_subbatch_and_regime_invariance(sampling_device):
    """R2 across the dispatcher's regimes: a batch of 512 rows (the throughput regime) against the same rows permuted and
    in sub-batches of 1 / 3 / 16 / 100 (the latency regime, other picks)."""
    x = logits(512, 4096, torch.bfloat16)
    ids = ids_for(x)
    full = run_all(x, 0.8, ids)
    perm = torch.randperm(512, generator=torch.Generator().manual_seed(1)).cuda()
    got = run_all(x[perm].contiguous(), 0.8, ids[perm])
    for k in full:
        assert same(got[k], full[k][perm]), k
    for k in (1, 3, 16, 100):
        idx = torch.randperm(512, generator=torch.Generator().manual_seed(k))[:k].cuda()
        got = run_all(x[idx].contiguous(), 0.8, ids[idx])
        for key in full:
            assert same(got[key], full[key][idx]), (key, k)


@pytest.mark.L1
def test_big_vocabulary(sampling_device):
    """A long row (one CTA per 16 KB share in the latency regime): the exact model, the cluster, staged and re-read
    members and batch invariance against a batch of 512."""
    x = logits(2, N_BIG, torch.bfloat16)
    ids = torch.tensor([N_BIG - 1, 12345], device="cuda")
    got = run_all(x, ids=ids)
    check_ref(got, x, ids=ids)
    for cfg in (
        C.LSEConfig(256, 1, 8, "regs", 8),
        C.LSEConfig(512, 1, 8, "smem", 4),
        C.LSEConfig(1024, 1, 8, "reread"),
    ):
        g2 = run_all(x, ids=ids, config=cfg)
        for k in got:
            assert same(g2[k], got[k]), (k, cfg.describe())
    xb = logits(512, N_BIG, torch.bfloat16, seed=2)
    xb[100] = x[0]
    big = run_all(xb, ids=torch.full((512,), N_BIG - 1, device="cuda"))
    for k in big:
        assert same(big[k][100], got[k][0]), f"{k}: batch invariance at N={N_BIG}"


@pytest.mark.L0
def test_temperature_forms(sampling_device):
    """``None``, a scalar, a per-row tensor of f16 / bf16 / f32 / f64 (f64 rounded to f32, declared); the invalid forms,
    among them a scalar that rounds in FP32 to infinity or zero (its scale ``LOG2E / T`` is 0 or infinite: NaN rows in
    some configurations and not in others) or to a subnormal (refused also where its scale is finite, as at 1e-38),
    each refused before any copy, and a value that is not a real number (a string, a bool) or an integer beyond the
    float range: each a ``ValueError``, like every input error."""
    x = logits(6, 2048, torch.bfloat16)
    assert same(softmax_batch_invariant(x), softmax_batch_invariant(x, 1.0))
    assert same(softmax_batch_invariant(x), softmax_batch_invariant(x, torch.ones(6, device="cuda")))
    base = uniform(6, 0.1, 2.1, seed=16, dtype=torch.float64)
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        t = base.to(dt)
        assert same(softmax_batch_invariant(x, t), R.lse_reference(x, t)["probs"])
    assert same(softmax_batch_invariant(x, base), R.lse_reference(x, base.to(torch.float32))["probs"])
    assert same(softmax_batch_invariant(x, 0.5), R.lse_reference(x, 0.5)["probs"])
    with pytest.raises(ValueError):
        softmax_batch_invariant(x, 0.0)
    xs = x[:, ::2]  # rows with a stride along the vocabulary: copied before the launch
    for T in (1e100, 1e-50, 1e-40, 1e-38):
        allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
        with pytest.raises(ValueError, match="FP32"):
            softmax(xs, T)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations  # refused before any copy
    for T in ("0.7", True, 10**400):  # not a real number, or an integer beyond the float range
        with pytest.raises(ValueError, match="temperature"):
            softmax(x, T)
    with pytest.raises(ValueError):
        softmax_batch_invariant(x, torch.ones(5, device="cuda"))
    with pytest.raises(ValueError):
        softmax(x, torch.ones(5, device="cuda"))


@pytest.mark.L0
def test_shared_dataflow_of_the_entries(sampling_device, monkeypatch):
    """R4 by construction: ``log_probs`` is the gathered log-softmax row of the class, its ``lse`` is the class's
    log-sum-exp, and an id outside the vocabulary gives NaN. Up to ``MAX_IDS_PER_ROW`` ids per row (one compiled kernel
    per multiple of 32 ids); more are refused before any allocation and before the kernel module is imported."""
    x = logits(16, 8192, torch.bfloat16)
    ids = ids_for(x)
    temps = uniform(16, 0.3, 1.3, seed=17)
    lp_row = lse_row(S.LOG_SOFTMAX, x, temps)["logprobs"]
    lp, lse = log_probs(x, ids, temps, return_lse=True)
    assert same(lp, lp_row[torch.arange(16, device="cuda"), ids])
    assert same(lse, lse_row(S.LSE, x, temps)["lse"])
    assert same(lp, log_probs(x, ids, temps))
    bad = torch.tensor([-1, 8192] + [1] * 14, device="cuda")
    lpb = log_probs(x, bad, temps)
    assert torch.isnan(lpb[:2]).all()
    assert same(lpb[2:], lp_row[torch.arange(2, 16, device="cuda"), bad[2:]])
    assert same(log_probs(x, ids.to(torch.int32), temps), lp)
    # the log-softmax op is the class's row; K ids per row are the row gathered K times (one launch), NaN per id
    assert same(log_softmax(x, temps), lp_row)
    # the ops serve batch_invariant=True only: the default (False) raises before entering the class
    with pytest.raises(BatchInvariantUnsupportedError, match=KEYWORD_DECLINE):
        cudnn.ops.sampling.log_softmax_forward(x, temps, batch_invariant=False)
    with pytest.raises(BatchInvariantUnsupportedError, match=KEYWORD_DECLINE):
        cudnn.ops.sampling.log_probs_forward(x, ids, temps)
    assert same(log_softmax(x, temps), lp_row)
    ar = torch.arange(16, device="cuda")
    ids3 = torch.stack([ids, bad, ids.flip(0)], dim=1)
    lp3, lse3 = log_probs(x, ids3, temps, return_lse=True)
    assert lp3.shape == (16, 3) and lp3.dtype == torch.float32 and same(lse3, lse)
    assert same(lp3[:, 0], lp) and same(lp3[:, 2], lp_row[ar, ids.flip(0)])
    assert torch.isnan(lp3[:2, 1]).all() and same(lp3[2:, 1], lpb[2:])
    ids40 = randint(8192, (16, 40), seed=18)  # two lane rounds of ids
    lp40 = log_probs(x, ids40, temps)
    assert lp40.shape == (16, 40) and same(lp40, lp_row[ar[:, None], ids40])
    assert same(log_probs(x, ids40.to(torch.int32), temps), lp40)
    ids_max = randint(8192, (16, sapi.MAX_IDS_PER_ROW), seed=19)
    assert same(log_probs(x, ids_max, temps), lp_row[ar[:, None], ids_max])
    ids_over = randint(8192, (16, sapi.MAX_IDS_PER_ROW + 1), seed=20)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "cudnn.sampling.batch_invariant.kernel", None)  # an import of the kernel now fails
        allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
        with pytest.raises(BatchInvariantUnsupportedError, match="ids per row"):
            log_probs(x, ids_over, temps, return_lse=True)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations  # refused before any allocation
    assert same(log_probs(x, ids[:, None], temps), lp[:, None])
    # softmax in fp32 is the fp32 input's class: the probabilities before the output conversion
    p32 = softmax(x, temps, out_dtype=torch.float32)
    assert p32.dtype == torch.float32 and same(p32, softmax(x.float(), temps))
    assert same(softmax(x, temps, out_dtype=torch.bfloat16), softmax(x, temps))
    with pytest.raises(BatchInvariantUnsupportedError):
        softmax(x, temps, out_dtype=torch.float16)
    with pytest.raises(ValueError):
        cudnn.ops.sampling.softmax_forward(x, temps, out_dtype=torch.float32)


@pytest.mark.L0
def test_masked_nan_and_infinite_rows(sampling_device):
    """The declared corners: a masked row (``-inf`` logits), an all-masked row, a NaN logit, an infinite logit."""
    N = 1000
    x = logits(4, N, torch.float32)
    x[0, 10:] = float("-inf")
    x[1, :] = float("-inf")
    x[2, 5] = float("nan")
    x[3, 7] = float("inf")
    got = run_all(x, full=True)
    ref = R.lse_reference(x, None, ids_for(x))
    assert same(got["probs"][0], ref["probs"][0]) and bool((got["probs"][0, 10:] == 0).all())
    assert same(got["lse"][0], ref["lse"][0])
    assert same(got["logprobs"][0, :10], ref["logprobs"][0, :10])
    assert bool(torch.isinf(got["logprobs"][0, 10:]).all())
    for r in (1, 2, 3):
        assert bool(torch.isnan(got["probs"][r]).all())
        assert bool(torch.isnan(got["lse"][r])) and bool(torch.isnan(got["logprobs"][r]).all())


@pytest.mark.L0
def test_determinism_graph_replay_and_pdl(sampling_device):
    """R1: repeated launches, PDL on, and CUDA-graph replay give the same bits."""
    x = logits(5, 4096, torch.bfloat16)
    ids = ids_for(x)
    temps = uniform(5, 0.5, 1.5, seed=19)
    ref = run_all(x, temps, ids)
    for _ in range(3):
        got = run_all(x, temps, ids)
        assert all(same(got[k], ref[k]) for k in ref)
    got = run_all(x, temps, ids, enable_pdl=True)
    assert all(same(got[k], ref[k]) for k in ref)
    got = run_all(x, temps, ids, enable_pdl=False)
    assert all(same(got[k], ref[k]) for k in ref)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(s):
            softmax_batch_invariant(x, temps)  # warm up (compile) outside the capture
            log_probs_batch_invariant(x, ids, temps, return_lse=True)
            torch.cuda.current_stream().synchronize()
            with torch.cuda.graph(g, stream=s):
                p = softmax_batch_invariant(x, temps)
                lp, lse = log_probs_batch_invariant(x, ids, temps, return_lse=True)
        torch.cuda.synchronize()
        p.zero_()
        lp.zero_()
        lse.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert same(p, ref["probs"]) and same(lp, ref["logp"]) and same(lse, ref["lse2"])
    finally:
        g.reset()


@pytest.mark.L0
def test_shapes_views_and_empty_batches(sampling_device):
    """3-D logits, a view into a wider tensor (read in place when its row stride is 16-byte aligned, copied otherwise:
    a placement), the output shapes and dtypes, K ids per row in 3-D, M = 0, and more rows than one launch covers
    (a zero-stride view of ``2^32 + 1`` rows) refused before any allocation."""
    N = 4096
    x = logits(8, 2 * N, torch.bfloat16)[:, :N]
    assert same(softmax_batch_invariant(x), softmax_batch_invariant(x.contiguous()))
    ids8 = ids_for(x)
    assert same(log_probs_batch_invariant(x, ids8), log_probs_batch_invariant(x.contiguous(), ids8))
    xo = logits(8, N + 8, torch.bfloat16)[:, :N]  # an odd pad: a 16-byte-aligned stride still, in place
    assert same(softmax_batch_invariant(xo), softmax_batch_invariant(xo.contiguous()))
    x3 = logits(6, N, torch.bfloat16).view(2, 3, N)
    ids3 = torch.zeros(2, 3, dtype=torch.long, device="cuda")
    p3 = softmax_batch_invariant(x3)
    assert p3.shape == (2, 3, N) and p3.dtype == torch.bfloat16
    assert same(p3.view(6, N), softmax_batch_invariant(x3.view(6, N)))
    lp3, lse3 = log_probs_batch_invariant(x3, ids3, return_lse=True)
    assert lp3.shape == (2, 3) and lse3.shape == (2, 3) and lp3.dtype == torch.float32
    assert same(lp3.view(6), log_probs_batch_invariant(x3.view(6, N), ids3.view(6)))
    ids3k = randint(N, (2, 3, 5), seed=20)
    lp3k = log_probs_batch_invariant(x3, ids3k)
    assert lp3k.shape == (2, 3, 5)
    assert same(lp3k.view(6, 5), log_probs_batch_invariant(x3.view(6, N), ids3k.view(6, 5)))
    assert log_softmax(x3).shape == (2, 3, N)
    with pytest.raises(ValueError):
        log_probs_batch_invariant(x3, ids3.view(6))
    with pytest.raises(ValueError):
        log_probs_batch_invariant(x3, torch.zeros(2, 3, 0, dtype=torch.long, device="cuda"))
    x0 = torch.empty(0, N, device="cuda", dtype=torch.bfloat16)
    assert softmax_batch_invariant(x0).shape == (0, N)
    lp0, lse0 = log_probs_batch_invariant(x0, torch.empty(0, dtype=torch.long, device="cuda"), return_lse=True)
    assert lp0.shape == (0,) and lse0.shape == (0,)
    for dt in (torch.float64, torch.int32):
        with pytest.raises(BatchInvariantUnsupportedError, match="lse.row"):
            softmax_batch_invariant(torch.zeros(2, N, device="cuda", dtype=dt))
    huge = torch.zeros(1, 1, device="cuda", dtype=torch.bfloat16).expand(2**32 + 1, 1)
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    with pytest.raises(BatchInvariantUnsupportedError, match=r"2\^31 - 1"):
        softmax_batch_invariant(huge, config=C.parse_config("T32_R1_V1"))  # one row per CTA, whatever the default picks
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations


@pytest.mark.L0
def test_default_path_does_not_enter_the_class(sampling_device, monkeypatch):
    """The ops serve ``batch_invariant=True`` only: without it (the default ``False``, or any value other than ``True``)
    they raise before the class is entered -- no argument check, no compilation, no launch; with it they enter the class."""

    def boom(*a, **k):
        raise AssertionError("the batch-invariant class was entered")

    monkeypatch.setattr(sapi, "lse_row", boom)
    x = logits(4, 1000, torch.float32)
    ids = ids_for(x)
    for kw in ({}, {"batch_invariant": False}, {"batch_invariant": None}, {"batch_invariant": 1}):
        with pytest.raises(BatchInvariantUnsupportedError, match=KEYWORD_DECLINE):
            cudnn.ops.sampling.softmax_forward(x, **kw)
        with pytest.raises(BatchInvariantUnsupportedError, match=KEYWORD_DECLINE):
            cudnn.ops.sampling.log_softmax_forward(x, **kw)
        with pytest.raises(BatchInvariantUnsupportedError, match=KEYWORD_DECLINE):
            cudnn.ops.sampling.log_probs_forward(x, ids, **kw)
    for fn in (
        lambda: cudnn.ops.sampling.softmax_forward(x, batch_invariant=True),
        lambda: cudnn.ops.sampling.log_softmax_forward(x, batch_invariant=True),
        lambda: cudnn.ops.sampling.log_probs_forward(x, ids, batch_invariant=True),
    ):
        with pytest.raises(AssertionError, match="was entered"):
            fn()


@pytest.mark.L0
def test_ops_carry_the_api_marker_and_range_each_launch(sampling_device, monkeypatch):
    """The three ops are marked experimental (``cudnn._api``) under their ``cudnn.ops.sampling`` names; with NVTX ranges
    on, a call is one API range around one kernel range, ``cudnn.kernel.<op>_fwd``."""
    from cudnn import _api

    names = ("softmax_forward", "log_softmax_forward", "log_probs_forward")
    for name in names:
        assert _api.api_info(getattr(cudnn.ops.sampling, name)) == _api.ApiInfo("cudnn.ops.sampling." + name, "experimental")
    events = []
    monkeypatch.setattr(_api, "enabled", True)
    monkeypatch.setattr(_api, "push", lambda name: events.append(("push", name)))
    monkeypatch.setattr(_api, "pop", lambda: events.append(("pop",)))
    # marked at import with the ranges off, so returned unwrapped: mark them again with the ranges on, under the recorded names
    ops = (getattr(cudnn.ops.sampling, n) for n in names)
    softmax_op, log_softmax_op, log_probs_op = (_api.cudnn_api(stability="experimental", name=_api.api_info(op).name)(inspect.unwrap(op)) for op in ops)
    x = logits(4, 1000, torch.bfloat16)
    softmax_op(x, batch_invariant=True)
    log_softmax_op(x, batch_invariant=True)
    log_probs_op(x, ids_for(x), batch_invariant=True)
    pushed = [event[1] for event in events if event[0] == "push"]
    assert pushed == [
        "cudnn.ops.sampling.softmax_forward",
        "cudnn.kernel.softmax_fwd",
        "cudnn.ops.sampling.log_softmax_forward",
        "cudnn.kernel.log_softmax_fwd",
        "cudnn.ops.sampling.log_probs_forward",
        "cudnn.kernel.log_probs_fwd",
    ]
    assert len(events) == 2 * len(pushed)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", DT, ids=["bf16", "f16", "f32"])
def test_sanity_against_torch(sampling_device, dtype):
    """A tolerance check only (nothing is promised relative to another implementation): the class's probabilities and
    log-probabilities are close to torch's fp32 softmax / log-softmax of the scaled rows."""
    N = 32000
    x = (torch.randn(8, N, generator=torch.Generator().manual_seed(21)) * 3).to(dtype).cuda()
    ids = ids_for(x)
    temps = uniform(8, 0.5, 1.5, seed=22)
    p = softmax(x, temps).float()
    lp, lse = log_probs(x, ids, temps, return_lse=True)
    xs = x.float() / temps[:, None]
    tol = {torch.bfloat16: 1e-2, torch.float16: 2e-3, torch.float32: 2e-6}[dtype]
    pt = torch.softmax(xs, dim=-1)
    assert torch.allclose(p, pt, rtol=tol, atol=tol * pt.max().item())
    assert torch.allclose(p.sum(-1), torch.ones(8, device="cuda"), atol=5e-3 if dtype != torch.float32 else 1e-5)
    lpt = torch.log_softmax(xs, dim=-1)
    assert torch.allclose(lp, lpt[torch.arange(8, device="cuda"), ids], rtol=1e-5, atol=2e-5)
    assert torch.allclose(lse, torch.logsumexp(xs, dim=-1), rtol=1e-6, atol=2e-5)
    # the 16-bit output member: torch's RNE conversion of the class's fp32 row, bit for bit; close to torch's row
    lpf = log_softmax(x, temps)
    if dtype != torch.float32:
        lp16 = log_softmax(x, temps, out_dtype=dtype)
        assert lp16.dtype == dtype and same(lp16, lpf.to(dtype))
        assert torch.allclose(lp16.float(), lpt, rtol=2e-2, atol=2e-2)
        other = torch.float16 if dtype == torch.bfloat16 else torch.bfloat16
        with pytest.raises(BatchInvariantUnsupportedError, match="out_dtype"):
            log_softmax(x, temps, out_dtype=other)
    else:
        assert same(log_softmax(x, temps, out_dtype=torch.float32), lpf)
        with pytest.raises(BatchInvariantUnsupportedError, match="out_dtype"):
            log_softmax(x, temps, out_dtype=torch.bfloat16)


@pytest.mark.L0
@pytest.mark.parametrize(
    "dtype,N",
    [(torch.bfloat16, 1000), (torch.float16, 4097)],
    ids=["bf16-1000", "f16-4097"],
)
def test_log_softmax_16bit_output_member(sampling_device, dtype, N):
    """The 16-bit log-softmax output member (``out_dtype`` the input dtype): bit for bit the exact CPU model under the three
    temperature forms, the same bits from every configuration kind (R3), a row alone equals the row inside a batch (R2),
    and the member is torch's RNE conversion of the fp32 row (the fp32 member is untouched by it)."""
    M = 37
    x = logits(M, N, dtype)
    temps = uniform(M, 0.25, 1.75, seed=23, dtype=dtype)
    for temp in (None, 0.37, temps):
        got = log_softmax(x, temp, out_dtype=dtype)
        ref = R.lse_reference(x, temp)
        assert same(got, ref["logprobs_cvt"]), f"temperature {temp!r}"
        assert same(got, log_softmax(x, temp).to(dtype))
    ref16 = log_softmax(x, temps, out_dtype=dtype)
    for cfg in _config_sample(4097, dtype):  # one member of each kind
        got = log_softmax_batch_invariant(x, temps, out_dtype=dtype, config=cfg)
        assert same(got, ref16), f"config {cfg.describe()} differs"
    for i in (0, 17, 36):
        one = log_softmax(x[i : i + 1].clone(), temps[i : i + 1], out_dtype=dtype)
        assert same(one[0], ref16[i]), f"row {i} differs between M=1 and M={M}"


@pytest.mark.L0
def test_preallocated_outputs(sampling_device):
    """Caller-owned output buffers (``out=``, ``lse_out=``): written in place and returned as given inside the
    ``TupleDict``, bit for bit the allocating call's values, for every op and output of the class; the contract (dtype,
    shape, contiguity, 16-byte alignment of the row outputs) refused rather than copied; ``batch_invariant=False`` refuses
    them too; a CUDA graph captured on caller-owned buffers replays into them for new inputs."""
    N, M = 4096, 5
    x = logits(M, N, torch.bfloat16)
    ids = ids_for(x)
    temps = uniform(M, 0.5, 1.5, seed=24)
    ref_p = softmax(x, temps)
    buf = torch.empty_like(x)
    v0 = buf._version
    r = cudnn.ops.sampling.softmax_forward(x, temps, batch_invariant=True, out=buf)
    assert isinstance(r, TupleDict) and tuple(r.keys()) == ("probs",)
    assert r["probs"] is buf and same(buf, ref_p)
    assert buf._version > v0, "the in-place write is recorded in the buffer's autograd version"
    ref_l = log_softmax(x, temps)
    buf32 = torch.empty(M, N, dtype=torch.float32, device="cuda")
    r = cudnn.ops.sampling.log_softmax_forward(x, temps, batch_invariant=True, out=buf32)
    assert isinstance(r, TupleDict) and tuple(r.keys()) == ("log_probs",) and r["log_probs"] is buf32
    assert same(buf32, ref_l)
    ref_l16 = log_softmax(x, temps, out_dtype=torch.bfloat16)
    buf16 = torch.empty_like(x)
    assert log_softmax(x, temps, out_dtype=torch.bfloat16, out=buf16) is buf16
    assert same(buf16, ref_l16)
    ref_t, ref_lse = log_probs(x, ids, temps, return_lse=True)
    lpb = torch.empty(M, dtype=torch.float32, device="cuda")
    lseb = torch.empty(M, dtype=torch.float32, device="cuda")
    versions = lpb._version, lseb._version
    r = cudnn.ops.sampling.log_probs_forward(x, ids, temps, batch_invariant=True, return_lse=True, out=lpb, lse_out=lseb)
    assert isinstance(r, TupleDict) and tuple(r.keys()) == ("log_probs", "lse")
    t2, l2 = r
    assert t2 is lpb and l2 is lseb and same(lpb, ref_t) and same(lseb, ref_lse)
    assert lpb._version > versions[0] and lseb._version > versions[1]
    ids2 = torch.stack([ids, (ids + 1) % N], dim=-1)  # K ids per row
    lpk = torch.empty(M, 2, dtype=torch.float32, device="cuda")
    assert log_probs(x, ids2, temps, out=lpk) is lpk
    assert same(lpk, log_probs(x, ids2, temps))
    # the contract: refused, never copied
    with pytest.raises(ValueError, match="dtype"):
        softmax(x, out=buf32)
    with pytest.raises(ValueError, match="shape"):
        log_softmax(x, out=torch.empty(M + 1, N, dtype=torch.float32, device="cuda"))
    with pytest.raises(ValueError, match="contiguous"):
        log_softmax(x, out=torch.empty(M, 2 * N, dtype=torch.float32, device="cuda")[:, ::2])
    with pytest.raises(ValueError, match="aligned"):
        log_softmax(x, out=torch.empty(M * N + 1, dtype=torch.float32, device="cuda")[1:].view(M, N))
    with pytest.raises(ValueError, match="shape"):
        log_probs(x, ids, temps, out=lpk)
    with pytest.raises(ValueError, match="lse_out"):
        log_probs(x, ids, temps, lse_out=lseb)
    with pytest.raises(ValueError, match=KEYWORD_DECLINE):
        cudnn.ops.sampling.softmax_forward(x, temps, batch_invariant=False, out=buf)
    # autograd: a buffer saved for backward makes backward raise PyTorch's in-place error; a buffer that requires grad, or
    # an inference tensor outside torch.inference_mode(), is refused (the kernel writes it outside autograd)
    w = torch.ones(M, N, device="cuda", requires_grad=True)
    saved = torch.zeros(M, N, device="cuda")
    loss = (w * saved).sum()
    log_softmax(x, temps, out=saved)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()
    with pytest.raises(ValueError, match="requires grad"):
        log_softmax(x, temps, out=torch.zeros(M, N, device="cuda", requires_grad=True))
    with pytest.raises(ValueError, match="requires grad"):
        log_probs(x, ids, temps, out=torch.zeros(M, device="cuda").requires_grad_())
    with torch.inference_mode():
        inf = torch.empty(M, N, device="cuda")
        assert log_softmax(x, temps, out=inf) is inf
    assert same(inf, ref_l)
    with pytest.raises(ValueError, match="inference"):
        log_softmax(x, temps, out=inf)
    # overlap: an output may not overlap an input (other than the row output aliasing the logits exactly) or another
    # output -- a partial overlap would read another row's values after a store
    xf = torch.randn(M, N, generator=torch.Generator().manual_seed(25)).cuda()
    with pytest.raises(ValueError, match="overlap"):
        log_probs(xf, ids, return_lse=True, lse_out=xf.view(-1)[:M])
    with pytest.raises(ValueError, match="overlap"):
        log_probs(xf, ids, return_lse=True, out=lpb, lse_out=lpb)
    big = torch.empty(M + 1, N, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="overlap"):
        softmax(big[:M], out=big[1:])
    # the exception needs the logits' own elements: an fp32 view spanning a strided bf16 view's bytes exactly maps other
    # elements (the review's case: every row differed from the out-of-place call); a temperature read from the output is
    # refused although its conversion copies it (the next call would read the output as its temperature)
    Mr, Nr = 257, 65536
    br = torch.empty(2 * Mr * Nr, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="overlap"):
        log_softmax(br.as_strided((Mr, Nr), (2 * Nr + 256, 1)), out=br.view(torch.float32).view(Mr, Nr))
    yf, yh = torch.empty(M, N, device="cuda"), torch.empty_like(x)
    with pytest.raises(ValueError, match="overlap"):
        log_softmax(x, yf[:, 0], out=yf)
    with pytest.raises(ValueError, match="overlap"):
        softmax(x, yh[:, 0], out=yh)
    # in place: the row output may be the logits themselves -- every configuration kind gives the out-of-place bits
    # (each thread writes the elements it read, after reading them)
    xb = logits(37, 4097, torch.bfloat16)
    tb = uniform(37, 0.25, 1.75, seed=26)
    ref_in = softmax(xb, tb)
    for cfg in _config_sample(4097, torch.bfloat16):
        xc = xb.clone()
        r = softmax_batch_invariant(xc, tb, config=cfg, out=xc)
        assert r is xc and same(xc, ref_in), f"in place differs: {cfg.describe()}"
    xc = xb.clone()
    assert same(
        log_softmax(xc, tb, out_dtype=torch.bfloat16, out=xc),
        log_softmax(xb, tb, out_dtype=torch.bfloat16),
    )
    xf2 = xb.float()
    xc = xf2.clone()
    assert same(log_softmax(xc, tb, out=xc), log_softmax(xf2, tb))
    # a CUDA graph on caller-owned buffers: the replay writes the new inputs' values into them
    xin = x.clone()
    outb = torch.empty_like(x)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(s):
            softmax(xin, temps, out=outb)
            torch.cuda.current_stream().synchronize()
            with torch.cuda.graph(g, stream=s):
                softmax(xin, temps, out=outb)
        torch.cuda.synchronize()
        x2 = logits(M, N, torch.bfloat16, seed=7)
        xin.copy_(x2)
        g.replay()
        torch.cuda.synchronize()
        assert same(outb, softmax(x2, temps))
    finally:
        g.reset()


@pytest.mark.L0
@pytest.mark.parametrize("where", ["logits", "token_ids", "temperature", "out"])
def test_negative_views_are_read_by_their_logical_values(sampling_device, where):
    """A view carrying PyTorch's negative bit (contiguous, its stored values the negated logical ones) is read by its logical
    values: negative logits, token ids and temperature give the bits of the resolved tensors; a negative ``out`` view is
    refused with ``ValueError`` (the kernel would store the output's bytes where the view's logical values are negated)."""
    x = logits(4, 1000, torch.bfloat16)
    ids = ids_for(x)
    temps = uniform(4, 0.5, 1.5, seed=32)

    def neg(t):
        v = torch._neg_view(-t)  # the logical values of t, stored negated
        assert v.is_neg() and v.is_contiguous() and torch.equal(v.resolve_neg(), t)
        return v

    if where == "logits":
        xn = neg(x)
        assert same(softmax(xn, temps), softmax(x, temps))
        assert same(log_softmax(xn, temps), log_softmax(x, temps))
        assert same(log_probs(xn, ids, temps), log_probs(x, ids, temps))
    elif where == "token_ids":
        assert same(log_probs(x, neg(ids), temps), log_probs(x, ids, temps))
        assert same(log_probs(x, neg(torch.stack([ids, ids.flip(0)], dim=1)), temps)[:, 0], log_probs(x, ids, temps))
    elif where == "temperature":
        assert same(softmax(x, neg(temps)), softmax(x, temps))
        assert same(log_probs(x, ids, neg(temps)), log_probs(x, ids, temps))
        assert same(softmax(x, neg(temps.double())), softmax(x, temps.double()))
    else:
        with pytest.raises(ValueError, match="negative"):
            softmax(x, temps, out=neg(torch.zeros_like(x)))
        with pytest.raises(ValueError, match="negative"):
            log_probs(x, ids, temps, return_lse=True, lse_out=neg(torch.zeros(4, device="cuda")))


@pytest.mark.L1
def test_in_place_row_output_at_a_large_shape(sampling_device):
    """The in-place promise where a partially overlapping buffer corrupted rows (570 of 600 at this vocabulary, by
    scheduling): the row output aliasing the logits exactly gives the out-of-place bits at 512 x 152064 for the softmax
    and the 16-bit log-softmax, and the one-row-shifted buffer is refused before any launch."""
    xb = logits(512, N_BIG, torch.bfloat16, seed=2)
    ref = softmax(xb)
    xc = xb.clone()
    assert softmax(xc, out=xc) is xc
    assert same(xc, ref)
    ref16 = log_softmax(xb, out_dtype=torch.bfloat16)
    xc = xb.clone()
    assert log_softmax(xc, out_dtype=torch.bfloat16, out=xc) is xc
    assert same(xc, ref16)
    big = torch.empty(513, N_BIG, dtype=torch.bfloat16, device="cuda")
    big[:512] = xb
    with pytest.raises(ValueError, match="overlap"):
        softmax(big[:512], out=big[1:])
    # no in-place alias when a token gather shares the launch (the generic entry only): the token's logit may lie in a
    # peer CTA's share that its row output already overwrote
    x4 = logits(5, 4096, torch.bfloat16)
    with pytest.raises(ValueError, match="overlap"):
        lse_row(
            S.Mode(probs=True, logp=True),
            x4,
            token_ids=ids_for(x4),
            out=x4,
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_overlap_check_is_skipped_without_buffers(monkeypatch):
    """Without an output buffer the overlap check touches no input (the eager entries that allocate their outputs pay no
    host time for it); with one, a contiguous tensor's byte range is its element count times the element size, a strided
    view's the largest offset plus one, and the partial overlap is refused. The in-place exception needs the input's own
    elements (the same dtype, shape, strides and start address): equal byte ranges with another element mapping are
    refused."""
    with monkeypatch.context() as patch:  # without an output buffer no input's byte range is formed
        patch.setattr(support, "byte_range", lambda t: pytest.fail("byte_range of an input without an output buffer"))
        support.check_no_overlap([("out", None), ("lse_out", None)], [("logits", torch.empty(4, 8)), ("ids", torch.empty(4))])
    x = torch.empty(4, 8)
    assert support.byte_range(x) == (x.data_ptr(), x.data_ptr() + 32 * 4)
    v = x[:, ::2]
    assert support.byte_range(v) == (x.data_ptr(), x.data_ptr() + (3 * 8 + 3 * 2 + 1) * 4)
    with pytest.raises(ValueError, match="overlap"):
        support.check_no_overlap([("out", v)], [("x", x)])
    support.check_no_overlap([("out", x)], [("x", x)], in_place=(("out", "x"),))
    b = torch.empty(2 * 5 * 64, dtype=torch.bfloat16)
    xs, ys = b.as_strided((5, 64), (144, 1)), b.view(torch.float32).view(5, 64)  # the review's layout, scaled down
    assert support.byte_range(xs) == support.byte_range(ys)
    for o, i in ((ys, xs), (x.view(torch.int32), x), (x.view(8, 4), x)):
        with pytest.raises(ValueError, match="overlap"):
            support.check_no_overlap([("out", o)], [("x", i)], in_place=(("out", "x"),))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_space_members_are_bounded_in_loads_per_thread():
    """Every member of the enumerated space issues at most ``LOADS_PER_THREAD_MAX`` loads per thread per pass: the
    re-read and staged forms unroll them, and beyond the bound the compile takes minutes or crashes (T32_R1_V1_RR at
    N = 65537: 4096 scalar loads). At large odd vocabularies (vector width 1) the single-CTA re-read members fall out,
    and the dispatcher still returns a member for both regimes, both output kinds and every SM count."""
    for N in (4097, 65537, 131073, 152065, 262145, 524289, 1048577):
        for eb in (2, 4):
            space = C.lse_valid_configs(N, eb)
            assert space, (N, eb)
            for cfg in space:
                assert cfg.elems_per_thread(N) // cfg.vec_elems <= C.LOADS_PER_THREAD_MAX, (N, eb, cfg.describe())
            members = set(space)
            for M in (1, 37, 4096):
                for sm in SM_COUNTS:
                    for row_output in (True, False):
                        cfg = C.default_config(N, M, eb, sm, row_output)
                        assert cfg in members, (N, eb, M, sm, row_output, cfg.describe())


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_forced_staged_config_checks_the_element_size():
    """A staged config is validated against the element size when it is known: f16 at N = 256 with a 4-element
    vector (8-byte loads; cp.async needs 16) is rejected, fp32 with the same vector is admitted."""
    cfg = C.LSEConfig(32, 1, 4, "smem")
    cfg.validate(256)
    cfg.validate(256, 4)
    with pytest.raises(ValueError, match="16-byte"):
        cfg.validate(256, 2)
    assert cfg.is_valid(256)


@pytest.mark.L0
def test_configuration_agreement_large_odd_vocabulary(sampling_device):
    """N = 65537 (vector width 1, 257 blocks padded to 512): the dispatcher's picks of both regimes and output kinds,
    the re-read member with the most loads per thread the space admits and a cluster member agree bit for bit and
    match the exact model."""
    N = 65537
    x = logits(3, N, torch.bfloat16)
    ids = ids_for(x)
    got = run_all(x, ids=ids)
    check_ref(got, x, ids=ids)
    space = C.lse_valid_configs(N, 2)
    heaviest = max(
        (c for c in space if c.stage == "reread"),
        key=lambda c: c.elems_per_thread(N) // c.vec_elems,
    )
    assert heaviest.elems_per_thread(N) // heaviest.vec_elems == C.LOADS_PER_THREAD_MAX
    picks = {C.default_config(N, M, 2, sm, ro) for M in (1, 4096) for sm in SM_COUNTS for ro in (True, False)}
    cluster = next(c for c in space if c.cluster > 1)
    for cfg in sorted(picks | {heaviest, cluster}, key=lambda c: c.describe()):
        g2 = run_all(x, ids=ids, config=cfg)
        for k in got:
            assert same(g2[k], got[k]), (k, cfg.describe())
    with pytest.raises(ValueError):
        lse_row(
            S.SOFTMAX,
            torch.zeros(2, 256, device="cuda", dtype=torch.float16),
            config=C.LSEConfig(32, 1, 4, "smem"),
        )


@pytest.mark.L0
def test_strided_views_are_copied(sampling_device):
    """A view whose stride along the vocabulary is not 1 (a strided column view, a transposed matrix, one column of an
    (N, 2) tensor) is copied first, a placement: the same bits as the contiguous copy, for every op."""
    N = 4097
    views = [
        logits(6, 2 * N, torch.bfloat16)[:, ::2],
        logits(N, 6, torch.bfloat16).t(),
        logits(N, 2, torch.bfloat16)[:, 0],
    ]
    for i, v in enumerate(views):
        assert v.stride(-1) != 1
        c = v.contiguous()
        assert same(softmax_batch_invariant(v), softmax_batch_invariant(c))
        assert same(log_softmax(v), log_softmax(c))
        ids = randint(N, v.shape[:-1], seed=27 + i)
        assert same(log_probs_batch_invariant(v, ids), log_probs_batch_invariant(c, ids))


@pytest.mark.L0
def test_per_row_temperature_shapes_through_the_public_entries(sampling_device):
    """3-D logits with a temperature tensor of the leading shape, of the flattened row count, on the CPU, or 0-d:
    accepted by the three ops alike and equal to the flattened call; a tensor of the batch dimension alone is rejected."""
    N = 2048
    x3 = logits(6, N, torch.bfloat16).view(2, 3, N)
    t6 = uniform(6, 0.5, 1.5, seed=30)
    ids3 = randint(N, (2, 3), seed=31)
    p_flat = softmax(x3.view(6, N), t6)
    lp_flat = log_softmax(x3.view(6, N), t6)
    g_flat = log_probs(x3.view(6, N), ids3.view(6), t6)
    for t in (t6.view(2, 3), t6, t6.cpu(), t6.view(2, 3).cpu()):
        assert same(softmax(x3, t).view(6, N), p_flat)
        assert same(log_softmax(x3, t).view(6, N), lp_flat)
        assert same(log_probs(x3, ids3, t).view(6), g_flat)
    t0 = torch.tensor(0.7, device="cuda")
    assert same(softmax(x3, t0), softmax(x3, 0.7))
    with pytest.raises(ValueError):
        softmax(x3, torch.ones(2, device="cuda"))
    with pytest.raises(ValueError):
        log_probs(x3, ids3, torch.ones(3, device="cuda"))


@pytest.mark.L0
def test_per_row_temperature_values_are_not_validated(sampling_device):
    """The documented contract: a per-row temperature tensor's values are not checked on the device (a check would
    need a synchronisation and break CUDA-graph capture). A 0 yields a NaN row (``c = inf``); the other rows are the
    model's, unaffected."""
    x = logits(4, 1000, torch.bfloat16)
    ids = ids_for(x)
    t = torch.tensor([1.0, 0.0, 0.5, 2.0], device="cuda")
    got = run_all(x, temp=t, ids=ids)
    for k, v in got.items():
        assert torch.isnan(v[1].float()).all(), k
    t_ref = t.clone()
    t_ref[1] = 1.0
    check_ref(got, x, temp=t_ref, ids=ids, rows=[0, 2, 3])


@pytest.mark.L0
def test_symbolic_oracle_temperature_broadcast_and_empty_rows(sampling_device):
    """The all-symbolic oracle broadcasts a one-element temperature tensor like the ops do and returns shaped empty
    outputs for an empty row selection, as the exact model does."""
    x = logits(2, 64, torch.bfloat16)
    one = torch.tensor([0.8], device="cuda")
    o = R.exact_rows(x, one, rows=(0, 1))
    r = R.lse_reference(x, one)
    for k in ("m", "s", "lse", "probs", "logprobs"):
        assert same(o[k], r[k]), k
    e = R.exact_rows(x, rows=())
    assert e["probs"].shape == (0, 64) and e["logprobs"].shape == (0, 64)
    assert e["m"].shape == (0,)
    e2 = R.lse_reference(x, rows=())
    assert e2["probs"].shape == (0, 64) and e2["logprobs"].shape == (0, 64)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_every_vocabulary_up_to_the_covered_size_has_a_member():
    """The space is non-empty for every dtype at every vocabulary up to ``VOCAB_COVERED`` (sampled: powers of two and
    their odd neighbours, the production sizes), the dispatcher's pick is a member, and an odd fp32 vocabulary just
    beyond it has no member: the dispatcher raises and the entry reports the class as unsupported there."""
    ns = sorted(
        {1, 2, 7, 255, 257, 32000, 151936, 152064}
        | {n for k in range(8, 22) for n in ((1 << k) - 1, 1 << k, (1 << k) + 1)}
        | {C.VOCAB_COVERED - 1, C.VOCAB_COVERED}
    )
    for N in (n for n in ns if n <= C.VOCAB_COVERED):
        for eb in (2, 4):
            space = C.lse_valid_configs(N, eb)
            assert space, (N, eb)
            assert C.default_config(N, 64, eb, 148, True) in set(space), (N, eb)
    with pytest.raises(ValueError, match="no configuration"):
        C.default_config(C.VOCAB_COVERED + 1, 64, 4, 148, True)
