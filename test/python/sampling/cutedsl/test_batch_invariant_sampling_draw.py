# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's tests/utils/test_batch_invariant_sampling_draw.py (e9d1911de3dc).

"""``cudnn.ops.sampling.from_probs_forward(..., batch_invariant=True)`` and ``cudnn.ops.sampling.from_logits_forward(...,
batch_invariant=True)``: the draw class ``sample.icdf.v1`` (the inverse CDF read off the canonical sum tree of the row's
weights, at the fp32 uniform of the request-keyed stream ``stream.philox4x32-10.splitmix-key.v1``).

Device-free: the pinned fingerprints, the symbolic prefix terms equal the exact model element by element, the tree-order
address maps, the stream's known-answer vectors (Random123, SplitMix64) and conversions, the model's draw follows the
weights, the degenerate rows, dispatcher membership over the grid and four SM counts (never a heavy share), the error
contract (``batch_invariant`` other than ``True`` raises before anything is written), the kernels' PTX (only the declared
forms). On an SM100 / SM103 / SM107 device with the CuTe DSL: tokens and validity bitwise against the exact model for
probability and logits inputs, bf16 / f16 / f32, across single-CTA / cluster / staged members and the dispatcher's
picks; the index gather; the generator-only call shape (the pair reserved as the operator's own path reserves it) and
per-row / scalar / uint64 keys; batch invariance the way the operator's kernel was probed (a row alone == the row at
slot 5 of 64 == at slot 5 of 8; a batch permutation moves no token) and key-not-slot; invalid rows and ``return_valid``;
the drawn distribution against the weights; R4 (the drawn token's log-probability is ``log_probs_forward`` of it);
determinism, CUDA-graph replay (no host synchronisation inside the capture) and PDL; caller-owned outputs; 3-D inputs,
views, M = 0; the stream kernel's words against the specification; with FlashInfer installed, its batch-invariant draws
and receipts bit for bit.

L0 holds the device-free tests and the device tests at the dispatcher's pick (two vocabularies per dtype); L1 the member
sweeps, every vocabulary, the 152064-token vocabulary and the 2^16 / 2^20-draw statistics.
"""

import inspect
import random
import struct
import sys

import pytest
import torch

import cudnn
import sampling_draw_reference as DR
from cudnn.quantize.batch_invariant.fp_interface import exact as fp32
from cudnn.sampling.batch_invariant import classes as CL
from cudnn.sampling.batch_invariant import draw_schedule as DS
from cudnn.sampling.batch_invariant import draw_spec as D
from cudnn.sampling.batch_invariant import schedule as C
from cudnn.sampling.batch_invariant import stream as S
from cudnn.sampling.batch_invariant import sterm as term
from determinism_utils import assert_bitwise
from sampling_draw_common import (
    DS as _DS,
    PDL as _PDL,
    SM_COUNTS,
    bad_ptx_ops,
    compile_device_free,
    logits,
    require_dsl,
    sm_split_cells,
    weights,
)
from test_utils import bitwise_bits

DT = [torch.bfloat16, torch.float16, torch.float32]

#: One block, a partial block (an odd vocabulary), 16 blocks, an odd long one, a long one.
NS = [64, 1000, 4096, 4097, 32768]
#: The vocabularies of the L0 cells (a single-CTA and a cluster pick at the suites' row counts).
NS_L0 = (1000, 32768)
N_BIG = 152064
#: The grid searched for cells at which the SM counts split the dispatcher's pick (``sm_split_cells``): a long odd and a
#: long vocabulary, row counts below and between the parts' SM counts.
SM_SPLIT_GRID = ((4097, 32768), (100, 180, 200))

# Random123's known-answer tests for philox4x32 with 10 rounds (kat_vectors): counter, key -> output.
PHILOX_KATS = [
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    (
        (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF),
        (0xFFFFFFFF, 0xFFFFFFFF),
        (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
    ),
    (
        (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
        (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
    ),
]


# ------------------------------------------------------------------------------------------------------ helpers


def keys(M, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randint(-(2**62), 2**62, (M,), generator=g).cuda(),
        torch.randint(0, 2**40, (M,), generator=g).cuda(),
    )


def temperatures(M, seed=0):
    """One positive temperature per row, built on the CPU."""
    return (torch.rand(M, generator=torch.Generator().manual_seed(seed)) + 0.5).cuda()


def same(a, b) -> bool:
    """The same shape, dtype and bytes (floats by their bits: ``-0.0`` is not ``+0.0``)."""
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(bitwise_bits(a.cpu()), bitwise_bits(b.cpu()))


def _cells(ns, ns_l0, dts=DT):
    """``(dtype, N, sweep)``: an L0 cell checks the dispatcher's pick through the public op at the vocabularies of
    ``ns_l0``; an L1 cell sweeps the sampled members too, at every vocabulary of ``ns``."""
    cells = []
    for N in ns:
        for dt in dts:
            if N in ns_l0:
                cells.append(pytest.param(dt, N, False, marks=pytest.mark.L0, id=f"{_DS[dt]}-{N}-pick"))
            cells.append(pytest.param(dt, N, True, marks=pytest.mark.L1, id=f"{_DS[dt]}-{N}-members"))
    return cells


def _configs(N, eb, k=6):
    """Members whose per-thread share is at most 512 elements (the draw's crossing pass unrolls per block; a 32-thread
    single-CTA member of a 1024-block row, never a dispatcher pick, compiles for twenty minutes): the first two, two
    cluster members, a staged member, a single-CTA member of >= 512 threads; the whole (bounded) space for bf16 at
    N = 1000."""
    cfgs = [c for c in C.all_valid_configs(N, eb) if c.elems_per_thread(N) <= 512]
    if eb == 2 and N == 1000:
        return cfgs
    picks = (
        cfgs[:2]
        + [c for c in cfgs if c.cluster > 1][:2]
        + [c for c in cfgs if c.stage == "smem"][:1]
        + [c for c in cfgs if c.threads_per_row >= 512 and c.cluster == 1][:1]
    )
    return list(dict.fromkeys(picks))[:k]


def probs_draw(p, s, o, **kw):
    """The generic entry (``draw_api.draw``) on weights with the public entries' PDL choice."""
    from cudnn.sampling.batch_invariant.draw_api import draw

    return draw(p, s, o, enable_pdl=_PDL, **kw)


def logits_draw(x, s, o, **kw):
    from cudnn.sampling.batch_invariant.draw_api import draw

    return draw(x, s, o, from_logits=True, enable_pdl=_PDL, **kw)


def sample_probs(p, **kw):
    """The public op under the flag: ``cudnn.ops.sampling.from_probs_forward``'s ``TupleDict`` (``samples[, valid]``)."""
    return cudnn.ops.sampling.from_probs_forward(p, batch_invariant=True, **kw)


def sample_logits(x, **kw):
    """The public op under the flag: ``cudnn.ops.sampling.from_logits_forward``'s ``TupleDict`` (``samples[, logp]``)."""
    return cudnn.ops.sampling.from_logits_forward(x, batch_invariant=True, **kw)


def log_probs(x, token_ids, temperature=None):
    """The row class's log-probabilities of ``token_ids`` under the flag (R4's reference)."""
    return cudnn.ops.sampling.log_probs_forward(x, token_ids, temperature, batch_invariant=True)["log_probs"]


# ----------------------------------------------------------------------------------------------- device-free


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_fingerprints_are_pinned():
    """The receipts: the draw's fingerprints are pinned byte for byte (the selection rule and the stream's identity enter
    the hash); one class with two weight forms behind the two entries; the input dtype enters nothing (exact
    widenings)."""
    assert D.spec_fingerprint(300) == "sample-icdf-99fad83ed63e5247"
    assert D.spec_fingerprint(1000) == "sample-icdf-f2947e7df54776f2"
    assert D.spec_fingerprint(300, from_logits=True, in_fmt="bf16") != D.spec_fingerprint(300)
    assert CL.class_name("sampling_from_probs") == "sample.icdf.v1"
    assert CL.class_name("sampling_from_logits") == "sample.icdf.v1"
    assert CL.fingerprint("sampling_from_probs", N=300, dtype="bf16") == "sample-icdf-99fad83ed63e5247"
    assert CL.fingerprint("sampling_from_probs", N=300, dtype=torch.float32) == (CL.fingerprint("sampling_from_probs", N=300, dtype=torch.bfloat16))
    assert CL.fingerprint("sampling_from_probs", N=1000, dtype="f16") == ("sample-icdf-f2947e7df54776f2")
    fl = CL.fingerprint("sampling_from_logits", N=300, dtype="bf16")
    assert fl.startswith("sample-icdf-") and fl != D.spec_fingerprint(300)
    assert fl == D.spec_fingerprint(300, from_logits=True, in_fmt="bf16")
    # the logits form with a temperature in the scale (the public op's `temperature`): another receipt per vocabulary
    flT = CL.fingerprint("sampling_from_logits", N=300, dtype="bf16", temperature=True)
    assert flT == "sample-icdf-14716b3a5bf29c2c" and flT != fl
    assert flT == D.spec_fingerprint(300, from_logits=True, in_fmt="bf16", temperature=True)
    assert CL.fingerprint("sampling_from_logits", N=300, dtype="bf16", temperature=False) == fl
    assert D.spec_fingerprint(301) != D.spec_fingerprint(300)
    assert D.SELECT_RULE == "first-present-positive-crossing;else-last-present-positive;invalid-unless-0<S<inf"
    assert D.spec_fingerprint(300, from_logits=True, in_fmt="bf16") == "sample-icdf-9833eeb37db7ac22"
    with pytest.raises(TypeError):
        CL.fingerprint("sampling_from_probs", N=300)
    with pytest.raises(ValueError):
        CL.fingerprint("sampling_from_probs", N=300, dtype="f64")
    assert S.STREAM_NAME == "stream.philox4x32-10.splitmix-key.v1"
    assert S.stream_fingerprint().startswith("stream-") and len(S.stream_fingerprint()) == 23


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("N", [8, 40, 300, 1000, 4097])
def test_symbolic_prefix_equals_the_exact_model(N):
    """The spec's inclusive-prefix terms, evaluated exactly, are the exact model's bits element by element; the total is
    the row class's canonical sum tree."""
    torch.manual_seed(N)
    sp = D.DrawSpec(N)
    p = torch.rand(N).to(torch.float32) * 0.01
    p[::7] = 0.0
    pl = p.double().tolist()
    folds, present, totals = DR.slot_folds(p, N)
    outer = DR.outer_prefix(*DR.node_tables(totals), sp.Kp)
    probe = sorted({0, 1, 7, 8, 255, 256, 257, 8 * 32, 8 * 32 + 9, 8 * 33, N // 2, N - 2, N - 1} & set(range(N)))
    for i in probe:
        ref = term.evaluate(sp.prefix_incl(0, i), lambda r, j: pl[j], {}, {})
        slot, e = divmod(i, 8)
        block, lane = divmod(slot, 32)
        assert ref == float(torch.add(outer[lane, block], folds[i])), (N, i)
    assert term.evaluate(sp.total(0), lambda r, j: pl[j], {}, {}) == DR.row_sum(p, N)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_address_maps_are_inverse():
    for N in (8, 300, 1000, 32768):
        Kp = C.padded_blocks(N)
        for i in (0, 1, 8, 255, 256, N - 1):
            if i < Kp * 256:  # only the tree's own elements have an address
                assert D.index_of_address(D.address_of_index(i, Kp), Kp) == i
    assert D.prefix_nodes(0, 0, 8) == [] and D.prefix_nodes(1, 0, 8) == [("lane", 0, 0)]
    assert D.prefix_nodes(0, 5, 8) == [("block", 0, 4), ("block", 2, 0)]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_stream_known_answers_and_conversions():
    """The stream specification: Random123's Philox4x32-10 vectors, SplitMix64's vectors, the key separates seeds and
    offsets, ``word(i)`` indexes as ``curand`` does, ``uniform32`` is ``curand_uniform``'s conversion (in (0, 1]),
    ``uniform64`` is exact and complement-symmetric, one block per draw on separate lanes."""
    for ctr, key, out in PHILOX_KATS:
        assert S.philox4x32_10(ctr, key) == out, (ctr, key)
    assert S.mix64(0) == 0xE220A8397B1DCDAF
    assert S.mix64(S.SPLITMIX_GOLDEN) == 0x6E789E6AA1B965F4
    assert S.mix64((2 * S.SPLITMIX_GOLDEN) & S.MASK64) == 0x06C45D188009454F
    ks = {S.request_key(s, o) for s in (0, 1, 42, 2**63 + 7) for o in (0, 1, 2, 3, 1000, 2**40)}
    assert len(ks) == 24
    a, b = S.words(42, 5, 0), S.words(42, 6, 0)
    assert all(x != y for x, y in zip(a, b, strict=True))
    for i in range(16):
        assert S.word(7, 11, i) == S.block(7, 11, i // 4)[i % 4]
    assert S.block(7, 11, 2**32) == S.philox4x32_10((0, 1, 0, 0), S.key_words(S.request_key(7, 11)))
    for w in (
        0,
        1,
        2,
        0x7FFFFFFF,
        0x80000000,
        0xFFFFFFFE,
        0xFFFFFFFF,
        0x00FFFFFF,
        0x01000001,
    ):
        u = S.uniform32(w)
        assert 0.0 < u <= 1.0 and u == fp32.to_f32(u)
        assert u == fp32.add(fp32.mul(fp32.to_f32(float(w)), 2.0**-32), 2.0**-33)
    assert S.uniform32(0) == 2.0**-33
    assert S.uniform32(0xFFFFFFFF) == 1.0 and S.uniform32(0xFFFFFF7F) < 1.0
    rng = random.Random(0)
    for _ in range(300):
        w1, w2 = rng.getrandbits(32), rng.getrandbits(32)
        u = S.uniform64(w1, w2)
        z = ((w2 << 32) | w1) >> 12
        assert u == (2 * z + 1) / 2.0**53 and 0.0 < u < 1.0
        assert S.uniform64(w1 ^ 0xFFFFFFFF, w2 ^ 0xFFFFFFFF) == 1.0 - u
    w = S.words(3, 4, 9)
    u32, u64 = S.uniforms(3, 4, 9)
    assert u32 == S.uniform32(w[0]) and u64 == S.uniform64(w[1], w[2])


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_model_draw_follows_the_weights_and_degenerate_rows():
    """The exact model: the drawn distribution over many keys follows ``p / S`` (a sanity bound, not a proof); the
    declared corners (an all-zero row, ``u = 1`` picks the mass, the smallest ``u`` skips zeros, NaN / inf rows)."""
    N = 64
    torch.manual_seed(2)
    p = torch.rand(N).to(torch.float32)
    p[5] = 3.0
    counts = torch.zeros(N)
    for k in range(2000):
        tok, ok, _, _ = DR.draw_row(p, N, S.uniforms(7, k, 0)[0])
        assert ok and 0 <= tok < N
        counts[tok] += 1
    freq, pn = counts / counts.sum(), p / p.sum()
    assert float((freq - pn).abs().max()) < 0.025 and int(counts.argmax()) == 5
    assert DR.draw_row(torch.zeros(10), 10, 0.5)[:2] == (-1, False)
    assert DR.draw_row(torch.tensor([0.0, 0.0, 1.0, 0.0]), 4, 1.0)[:2] == (2, True)
    assert DR.draw_row(torch.tensor([0.0, 0.0, 1.0, 0.0]), 4, 2.0**-33)[:2] == (2, True)
    assert DR.draw_row(torch.tensor([1.0, float("nan")]), 2, 0.3)[:2] == (-1, False)
    assert DR.draw_row(torch.tensor([1.0, float("inf")]), 2, 0.3)[:2] == (-1, False)


# ------------------------------------------------------------------------------ the positivity condition of the rule
def _masked_row(N: int, seed: int = 1) -> torch.Tensor:
    """A random f32 weight row with about half of its elements masked to zero (``torch.rand`` of a seeded generator)."""
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(N, generator=g)
    w[torch.rand(N, generator=g) < 0.5] = 0.0
    return w


#: ``(N, seed at offset 0, the zero-weight slot head)``: keys whose fp32 uniform lands between a slot's last inclusive
#: prefix and the next slot's ``outer`` on ``_masked_row(N)`` where that slot's head has weight zero. The two prefixes
#: are different ``add`` chains over the same nodes (equal exactly, a rounding apart in binary32), so under the
#: first-crossing rule without the positivity condition the model and the kernel drew the masked head.
MASKED_HEAD_CASES = [(4096, 116849, 4024), (32768, 79527, 712)]


def _tree_prefixes(w: torch.Tensor, N: int):
    """The model's inclusive prefixes in tree order, with the weights and the presence in that order (``Kp * 256``)."""
    Kp = C.padded_blocks(N)
    folds, present, totals = DR.slot_folds(w, N)
    outer = DR.outer_prefix(*DR.node_tables(totals), Kp)

    def tree(v):
        return v.view(Kp, 32, 8).permute(1, 0, 2).reshape(-1)

    wt = torch.zeros(Kp * 256, dtype=torch.float32)
    wt[:N] = w
    incl = torch.add(outer.reshape(-1, 1).expand(32 * Kp, 8).reshape(-1), tree(folds))
    return incl, tree(wt), tree(present)


def _u_in_gap(lo: float, hi: float, Ssum: float):
    """An fp32 uniform whose threshold ``mul(u, S)`` lies in ``(lo, hi]`` (``hi / S`` stepped by ulps), or ``None``."""
    b = S.f32_bits(fp32.to_f32(hi / Ssum))
    for d in range(-8, 9):
        u = struct.unpack("<f", struct.pack("<I", b + d))[0]
        if 0.0 < u <= 1.0 and lo < fp32.mul(u, Ssum) <= hi:
            return u
    return None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "gaps",
    [pytest.param(16, marks=pytest.mark.L0, id="first-16-gaps"), pytest.param(None, marks=pytest.mark.L1, id="every-gap")],
)
def test_zero_weight_slot_heads_are_never_drawn(gaps):
    """The positivity condition of the rule, on the model: the pinned keys hit a slot-boundary gap whose head has weight
    zero (without the condition the model drew tokens 4024 / 712 of weight zero); every such gap of the two rows (the
    first ``gaps`` of each row), probed with a threshold inside it, draws a positive weight; the fallback above every
    prefix is the last positive element."""
    for N, seed, head in MASKED_HEAD_CASES:
        w = _masked_row(N)
        assert float(w[head]) == 0.0
        Kp = C.padded_blocks(N)
        incl, w_tree, p_tree = _tree_prefixes(w, N)
        u = S.uniforms(seed, 0, 0)[0]
        tok, ok, Ssum, thr = DR.draw_row(w, N, u)
        assert ok and float(w[tok]) > 0.0 and tok != head, (N, tok)
        a0 = D.address_of_index(head, Kp)
        assert float(incl[a0 - 1]) < thr <= float(incl[a0]), "the pinned key no longer hits the gap"
        heads = torch.arange(1, 32 * Kp) * 8
        heads = heads[p_tree[heads] & (w_tree[heads] == 0) & (incl[heads] > incl[heads - 1])]
        assert len(heads) > 20, len(heads)
        probed = 0
        for a in heads.tolist()[:gaps]:
            u = _u_in_gap(float(incl[a - 1]), float(incl[a]), Ssum)
            if u is None:
                continue
            tok, ok, _, _ = DR.draw_row(w, N, u)
            assert ok and float(w[tok]) > 0.0, (N, a, tok)
            probed += 1
        assert probed > 10, probed
    last_pos = torch.tensor([0.0, 2.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert DR.draw_row(last_pos, 9, 1.0)[:2] == (3, True)


@pytest.mark.cpu_only_test
@pytest.mark.L1
def test_fingerprint_terms_share_the_row_maximum():
    """The logits form's terms embed one row-maximum term (built once per row), so the DAG is linear in the vocabulary
    and the fingerprint of the production vocabulary computes (a quadratic DAG would not finish)."""
    N = 2400
    sp = D.DrawSpec(N, from_logits=True, in_fmt="bf16")
    assert term.size(sp.total(0)) < 12 * N
    f = D.spec_fingerprint(152064, from_logits=True, in_fmt="bf16")
    assert f.startswith("sample-icdf-")


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_dispatcher_borrows_the_shared_space_pick():
    """The draw's dispatcher borrows the row class's two-pass pick WITHOUT that class's lse-only rules
    (``shared_default_config``), so a rule added for softmax / log_softmax / log_probs cannot move a draw's pick. Where the
    draw depends on the borrowed pick -- the throughput regime (rows >= SMs) of the vocabularies over 2^19, whose own
    re-read candidate exceeds ``SHARE_MAX`` -- its pick is that pick at one row per CTA wherever the pick keeps the share
    within ``SHARE_MAX``, and every pick is a member at one row per CTA within that bound. The expectation comes from the
    live resolvers, not a table of picks: a dispatcher that consulted the row class's own ``default_config`` (whose
    long-row re-reading clusters are not members of the shared space) or fell through to its last resort fails here."""
    borrowed = 0
    for sm in SM_COUNTS:
        for N in (1000000, 1000001, 1048576, 2097152):
            for eb in (2, 4):
                members = set(C.all_valid_configs(N, eb))
                for M in (sm, 1024, 4096, 16384):
                    pick = DS.draw_config(N, M, eb, sm)
                    assert pick in members and pick.rows_per_cta == 1, (N, eb, M, sm, pick.describe())
                    assert pick.elems_per_thread(N) <= DS.SHARE_MAX, (N, eb, M, sm, pick.describe())
                    two = C.shared_default_config(N, M, eb, sm, row_output=False)
                    assert two in members, (N, eb, M, sm, two.describe())
                    if two.elems_per_thread(N) <= DS.SHARE_MAX:
                        want = C.LSEConfig(two.threads_per_row, 1, two.vec_elems, two.stage, two.cluster)
                        assert pick == want, (N, eb, M, sm, pick.describe(), want.describe())
                        borrowed += 1
    assert borrowed, "no cell of the grid depends on the borrowed pick"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_dispatcher_picks_are_members_of_the_space():
    """R3 membership: every pick of the draw's closed-form dispatcher, over the grid, both element widths and the SM
    counts of the SM100 / SM103 / SM107 parts, is a member of the enumerated space at one row per CTA, never a heavy
    share (above 512 elements per thread: the crossing pass unrolls per element and such members compile for minutes),
    and never a register-resident share above ``REGS_SHARE_MAX`` where the space has a member of the pick's cluster at
    or below it (the kernel stages a longer one in shared memory: ``STAGE_ABOVE_ELEMS``, the same number)."""
    try:
        from cudnn.sampling.batch_invariant.draw_kernel import STAGE_ABOVE_ELEMS

        assert STAGE_ABOVE_ELEMS == DS.REGS_SHARE_MAX
    except ImportError:  # no CuTe DSL in this environment: the kernel module is not importable
        pass
    for N in (8, 64, 1000, 4097, 32000, 32768, 128256, 152064, 65537, 262145):
        for eb in (2, 4):
            space = C.all_valid_configs(N, eb)
            members = set(space)
            for M in (1, 4, 37, 256, 4096):
                for sm in SM_COUNTS:
                    cfg = DS.draw_config(N, M, eb, sm)
                    assert cfg in members and cfg.rows_per_cta == 1, (N, eb, M, sm, cfg.describe())
                    assert cfg.elems_per_thread(N) <= DS.SHARE_MAX, (N, eb, M, sm, cfg.describe())
                    if cfg.stage == "regs" and cfg.elems_per_thread(N) > DS.REGS_SHARE_MAX:
                        light = [c for c in space if c.cluster == cfg.cluster and c.elems_per_thread(N) <= DS.REGS_SHARE_MAX]
                        assert not light, (N, eb, M, sm, cfg.describe(), light[0].describe())
    with pytest.raises(ValueError, match="no configuration"):
        DS.draw_config(C.VOCAB_COVERED + 1, 64, 4, 148)
    # an fp32 row beyond 2^21 whose lightest member has a 4096-element share: refused (minutes and tens of GB to compile)
    with pytest.raises(ValueError, match="elements per thread"):
        DS.draw_config(2**21 + 256, 64, 4, 204)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_unsupported_inputs_raise_before_any_kernel():
    """A CPU tensor is outside the class (the error names it). More output rows than one launch covers are outside it
    too: the draw kernel launches ``ceil(M / rows per CTA)`` row groups of its whole cluster along grid X, with no
    grid-stride loop, and CUDA's grid X stops at ``2^31 - 1`` (checked on the host, no tensor of that many rows)."""
    from cudnn.sampling.batch_invariant._support import BatchInvariantUnsupportedError
    from cudnn.sampling.batch_invariant.api import LSE_ROW_ARCHS
    from cudnn.sampling.batch_invariant.draw_api import DRAW_ARCHS, check_draw_launch_grid, draw

    assert tuple(DRAW_ARCHS) == LSE_ROW_ARCHS  # the directory's device gate (``sampling_device``) is the class's
    x = torch.rand(4, 64, dtype=torch.bfloat16)
    s = torch.zeros(4, dtype=torch.int64)
    with pytest.raises(BatchInvariantUnsupportedError, match="sample.icdf"):
        sample_probs(x, seed=s, offset=s)
    with pytest.raises(BatchInvariantUnsupportedError, match="sample.icdf"):
        sample_logits(x, seed=s, offset=s)
    with pytest.raises(BatchInvariantUnsupportedError, match="sample.icdf"):
        sample_probs(x.double(), seed=s, offset=s)
    with pytest.raises(ValueError, match="log-probability"):
        draw(x, s, s, return_logprob=True)
    with pytest.raises(BatchInvariantUnsupportedError, match=r"sample\.icdf\.v1.*2\^31 - 1"):
        check_draw_launch_grid(C.parse_config("T32_R1_V1"), 2**32 + 1)  # 2^32 + 1 rows at N = 1, the row class's case
    # explicit members, so that a tuning change cannot move the cases; launched: the CTAs of one row group along grid X
    for desc, N, launched in (
        ("T32_R1_V1", 1, 1),  # one row per CTA
        ("T32_R2_V4", 64, 1),  # two rows per CTA
        ("T32_R1_V1_C2", 4097, 2),  # a cluster of two CTAs
        ("T128_R1_V8_RR_C8", 151936, 8),  # a re-reading cluster: all 8 CTAs launch, though 5 own a block of the row
    ):
        cfg = C.parse_config(desc)
        cfg.validate(N, 2)
        top = (2**31 - 1) // launched * cfg.rows_per_cta  # the most rows one launch covers
        check_draw_launch_grid(cfg, top)
        with pytest.raises(BatchInvariantUnsupportedError, match=r"2\^31 - 1"):
            check_draw_launch_grid(cfg, top + 1)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("op", ["from_probs_forward", "from_logits_forward"])
def test_batch_invariant_other_than_true_raises(op, monkeypatch):
    """The public ops serve ``batch_invariant=True`` only: the default, ``False`` and every other value raise the class's
    error naming the keyword before anything is read or written (a caller-owned output keeps its contents). The refusal
    is the row ops' own helper (``api._keyword_error``), given the class's name."""
    from cudnn.sampling.batch_invariant import api as sapi
    from cudnn.sampling.batch_invariant._support import BatchInvariantUnsupportedError
    from cudnn.sampling.batch_invariant.draw_api import CLASS

    fn = getattr(cudnn.ops.sampling, op)
    x = torch.rand(4, 64, dtype=torch.bfloat16)
    s = torch.arange(4, dtype=torch.int64)
    out = torch.full((4,), -7, dtype=torch.int32)
    for kw in ({}, {"batch_invariant": False}, {"batch_invariant": None}, {"batch_invariant": 1}, {"batch_invariant": "True"}):
        with pytest.raises(BatchInvariantUnsupportedError, match="batch_invariant"):
            fn(x, seed=s, offset=s, out=out, **kw)
    assert out.tolist() == [-7] * 4
    calls = []
    helper = sapi._keyword_error
    monkeypatch.setattr(sapi, "_keyword_error", lambda *a: calls.append(a) or helper(*a))
    with pytest.raises(BatchInvariantUnsupportedError):
        fn(x, seed=s, offset=s)
    assert calls == [(op, False, CLASS)], calls


# The admitted PTX forms (the row kernels' suite): the `.rn` arithmetic incl. the mixed-precision forms, the exact
# conversions and selects, the two declared MUFU instructions, `max.f32`; the stream's integer forms are not fp-like.
IR_CASES = [
    ("f32", 4096, (128, 1, 4), False, False, False, False),  # probabilities, single CTA
    (
        "bf16",
        152064,
        (128, 1, 8, "regs", 8),
        True,
        True,
        False,
        True,
    ),  # logits, cluster, per-row T, the token's logp
    (
        "bf16",
        32768,
        (64, 1, 8, "regs", 4),
        True,
        False,
        True,
        False,
    ),  # logits, cluster, index gather
]


@pytest.mark.L0
@pytest.mark.host_only(100)
@pytest.mark.parametrize("dtype,N,cfg,from_logits,trow,idx,lp", IR_CASES, ids=lambda v: str(v))
def test_draw_ir_uses_only_declared_forms(tmp_path, dtype, N, cfg, from_logits, trow, idx, lp):
    """Compile one kernel per code path, launching nothing, and check the PTX: `.rn` arithmetic only, `ex2.approx` iff
    logits and `lg2.approx` iff the token's log-probability, a division only for the per-row temperature (the draw never
    divides), the stream's `cvt.rn.f32.u32` and Philox multiplies, the cluster forms only in cluster members,
    `griddepcontrol` in every kernel (PDL is a runtime launch argument), no fast-math anywhere."""
    require_dsl()
    code = (
        "from cudnn.sampling.batch_invariant.schedule import LSEConfig\n"
        "from cudnn.sampling.batch_invariant.draw_kernel import get_compiled_kernel\n"
        f"compile_for_device(get_compiled_kernel, {dtype!r}, {N}, LSEConfig{cfg}, {from_logits}, {trow}, {idx}, {lp}, False)\n"
    )
    _, ptx = compile_device_free(tmp_path, code)
    bad = bad_ptx_ops(ptx)
    assert not bad, f"PTX contains non-admitted floating-point forms: {bad}"
    assert "ftz" not in ptx.replace("ex2.approx.ftz.f32", "").replace("lg2.approx.ftz.f32", "")
    assert ("ex2.approx.ftz.f32" in ptx) == from_logits and ("lg2.approx.ftz.f32" in ptx) == lp
    assert ("div.rn.f32" in ptx) == trow  # LOG2E / T_row only: the draw never divides
    assert "griddepcontrol.wait" in ptx and "griddepcontrol.launch_dependents" in ptx
    assert "cvt.rn.f32.u32" in ptx and ("mul.wide.u32" in ptx or "mul.hi.u32" in ptx)
    Cc = cfg[4] if len(cfg) > 4 else 1
    assert ("barrier.cluster" in ptx) == (Cc > 1) and ("ld.shared::cluster.b32" in ptx) == (Cc > 1)


# ----------------------------------------------------------------------------------------------- on the device


@pytest.mark.L0
def test_stream_words_match_the_specification(sampling_device):
    """The stream kernel's words and both uniforms equal the CPU specification for every key and draw (64 keys x 37
    draws), the same key gives the same words at any row of any batch, and the kernel is deterministic."""
    from cudnn.sampling.batch_invariant.stream_kernel import stream_words

    rng = random.Random(1)
    seeds = [0, 1, 42, 2**63 - 1, -1, -(2**63)] + [rng.getrandbits(64) - 2**63 for _ in range(58)]
    offsets = [0, 1, 2, 3, 1000, 2**40] + [rng.getrandbits(63) for _ in range(58)]
    draws = 37
    s = torch.tensor(seeds, dtype=torch.int64, device="cuda")
    o = torch.tensor(offsets, dtype=torch.int64, device="cuda")
    w, u32, u64 = stream_words(s, o, draws)
    torch.cuda.synchronize()
    w, u32, u64 = w.cpu(), u32.cpu(), u64.cpu()
    ref = S.reference_words(seeds, offsets, draws)
    for b in range(len(seeds)):
        for d in range(draws):
            got = tuple(int(x) & 0xFFFFFFFF for x in w[b, d].tolist())
            assert got == ref[b][d], (b, d)
            r32, r64 = S.uniforms(seeds[b], offsets[b], d)
            assert u32[b, d].item() == r32 and u64[b, d].item() == r64, (b, d)
    w2, u2, _ = stream_words(
        torch.tensor([5, 9, 5, 7], device="cuda"),
        torch.tensor([1, 1, 1, 2], device="cuda"),
        4,
    )
    assert torch.equal(w2[0], w2[2]) and torch.equal(u2[0], u2[2])
    w1, _, _ = stream_words(torch.tensor([5], device="cuda"), torch.tensor([1], device="cuda"), 4)
    assert torch.equal(w1[0], w2[0]) and not torch.equal(w2[1], w2[0])
    for _ in range(3):
        w3, u3, _ = stream_words(s, o, draws)
        assert torch.equal(w3.cpu(), w) and torch.equal(u3.cpu(), u32)


@pytest.mark.parametrize("dtype,N,sweep", _cells(NS, NS_L0))
def test_probs_match_exact_model_across_configs(sampling_device, dtype, N, sweep):
    """Tokens and validity equal the exact model bit for bit for the dispatcher's pick through the public op and (the
    member sweep) for every configuration sampled (single-CTA, cluster, staged)."""
    M = 37
    p = weights(M, N, dtype)
    s, o = keys(M)
    ref = DR.draw_reference(p, s.tolist(), o.tolist())
    for cfg in _configs(N, dtype.itemsize) if sweep else []:
        got = probs_draw(p, s, o, config=cfg)
        assert torch.equal(got["samples"].cpu().long(), ref["samples"]), cfg.describe()
        assert torch.equal(got["valid"].cpu(), ref["valid"]), cfg.describe()
    res = sample_probs(p, seed=s, offset=o, return_valid=True)
    assert list(res.keys()) == ["samples", "valid"]
    tok, ok = res
    assert tok.dtype == torch.int32 and ok.dtype == torch.bool
    assert torch.equal(tok.cpu().long(), ref["samples"]) and torch.equal(ok.cpu(), ref["valid"])


@pytest.mark.parametrize("dtype,N,sweep", _cells(NS, NS_L0))
def test_logits_match_exact_model_and_logprob(sampling_device, dtype, N, sweep):
    """The logits form: tokens and validity equal the exact model (the ``lse.row`` weights with per-row temperatures)
    for every configuration sampled (the member sweep), and R4: the drawn token's log-probability is ``log_probs_forward``
    of it, bit for bit; the public op (no temperature; per-row and scalar temperatures with the log-probability) equals
    the model and the generic entry."""
    M = 11
    x = logits(M, N, dtype)
    s, o = keys(M, 3)
    temps = temperatures(M, 3)
    ref = DR.draw_reference(x, s.tolist(), o.tolist(), from_logits=True, temperature=temps)
    assert bool(ref["valid"].all())
    for cfg in _configs(N, dtype.itemsize) if sweep else []:
        got = logits_draw(x, s, o, temperature=temps, return_logprob=True, config=cfg)
        assert torch.equal(got["samples"].cpu().long(), ref["samples"]), cfg.describe()
        assert torch.equal(got["valid"].cpu(), ref["valid"]), cfg.describe()
        lp_ref = log_probs(x, got["samples"].long(), temps)
        assert same(got["logp"], lp_ref), "the drawn token's log-prob is log_probs of it"
    ref0 = DR.draw_reference(x, s.tolist(), o.tolist(), from_logits=True)
    res = sample_logits(x, seed=s, offset=o)
    assert list(res.keys()) == ["samples"]
    tok = res["samples"]
    assert tok.dtype == torch.int32 and torch.equal(tok.cpu().long(), ref0["samples"])
    # the public op's temperature (per row, and a scalar) and return_logprob: the generic entry's draw at the dispatcher's
    # pick, the log-probability log_probs' at the token (the trainer's value, full distribution)
    got = logits_draw(x, s, o, temperature=temps, return_logprob=True)
    res = sample_logits(x, seed=s, offset=o, temperature=temps, return_logprob=True)
    assert list(res.keys()) == ["samples", "logp"]
    tok_t, lp_t = res
    assert torch.equal(tok_t, got["samples"]) and same(lp_t, got["logp"])
    lp_ref = log_probs(x, tok_t.long(), temps)
    assert same(lp_t, lp_ref)
    assert torch.equal(tok_t.cpu().long(), ref["samples"])
    tok_s = sample_logits(x, seed=s, offset=o, temperature=0.37)["samples"]
    got_s = logits_draw(x, s, o, temperature=0.37)["samples"]
    assert torch.equal(tok_s, got_s)


@pytest.mark.L1
def test_big_vocabulary(sampling_device):
    """N = 152064 (594 blocks padded to 1024): the exact model, three members and the dispatcher's picks of both
    regimes agree, and a row alone equals the row inside a batch of 512."""
    x = logits(2, N_BIG, torch.bfloat16)
    s, o = keys(2, 5)
    ref = DR.draw_reference(x, s.tolist(), o.tolist(), from_logits=True)
    for cfg in _configs(N_BIG, 2, 3) + [None]:
        got = logits_draw(x, s, o, return_logprob=True, config=cfg)
        assert torch.equal(got["samples"].cpu().long(), ref["samples"]) and bool(got["valid"].all())
        lp_ref = log_probs(x, got["samples"].long())
        assert same(got["logp"], lp_ref)
    xb = logits(512, N_BIG, torch.bfloat16, seed=2)
    xb[100] = x[0]
    sb, ob = keys(512, 6)
    sb[100], ob[100] = s[0], o[0]
    big = sample_logits(xb, seed=sb, offset=ob)["samples"]
    assert int(big[100]) == int(ref["samples"][0])


@pytest.mark.L0
def test_batch_invariance_the_way_the_operator_was_probed(sampling_device):
    """The probe that found the operator's own sampler slot-dependent, run on the flag: row 5's token alone == at slot 5
    of a batch of 64 == at slot 5 of a batch of 8 (same per-row seed / offset); a batch permutation moves no token; for
    probabilities and for logits."""
    g = torch.Generator().manual_seed(0)
    N, M = 32000, 64
    probs = torch.softmax(torch.randn(M, N, generator=g) * 2, dim=-1).cuda()
    lg = (torch.randn(M, N, generator=g) * 2).cuda()
    seed = torch.full((M,), 1234, dtype=torch.int64, device="cuda")
    off = torch.full((M,), 7, dtype=torch.int64, device="cuda")
    perm = torch.roll(torch.arange(M, device="cuda"), 1)
    for fn, x in ((sample_probs, probs), (sample_logits, lg)):
        a = fn(x, seed=seed, offset=off)["samples"]
        again = fn(x, seed=seed, offset=off)["samples"]
        assert torch.equal(a, again)
        alone = fn(x[5:6].clone(), seed=seed[:1], offset=off[:1])["samples"]
        a8 = fn(x[:8], seed=seed[:8], offset=off[:8])["samples"]
        assert int(alone[0]) == int(a[5]) == int(a8[5])
        ap = fn(x[perm], seed=seed[perm], offset=off[perm])["samples"]
        assert torch.equal(ap, a[perm]), "a batch permutation moved a token"


@pytest.mark.L0
def test_batch_invariance_and_key_not_slot(sampling_device):
    """R2 and the key: rows alone equal their rows in the batch; a permuted batch permutes the tokens; the same key at
    another slot draws the same token from the same row; other keys draw (almost surely) other tokens."""
    N, M = 4096, 64
    p = weights(M, N, torch.float32)
    s, o = keys(M, 9)
    full = sample_probs(p, seed=s, offset=o)["samples"]
    for i in (0, 17, 63):
        one = sample_probs(p[i : i + 1].clone(), seed=s[i : i + 1], offset=o[i : i + 1])["samples"]
        assert torch.equal(one, full[i : i + 1])
    perm = torch.randperm(M, generator=torch.Generator().manual_seed(1)).cuda()
    got = sample_probs(p[perm].contiguous(), seed=s[perm], offset=o[perm])["samples"]
    assert torch.equal(got, full[perm])
    for k in (1, 3, 16):
        idx = torch.randperm(M, generator=torch.Generator().manual_seed(k))[:k].cuda()
        got = sample_probs(p[idx].contiguous(), seed=s[idx], offset=o[idx])["samples"]
        assert torch.equal(got, full[idx]), k
    same_key = sample_probs(p[17].repeat(4, 1), seed=s[17].repeat(4), offset=o[17].repeat(4))["samples"]
    assert bool((same_key == full[17]).all())
    other = sample_probs(p[17].repeat(64, 1), seed=s[17].repeat(64), offset=o[17] + torch.arange(64, device="cuda"))["samples"]
    assert len(set(other.tolist())) > 8


@pytest.mark.L0
def test_generator_only_call_shape_and_key_forms(sampling_device):
    """One output row: a call with only a ``generator`` reserves ``(seed, offset)`` exactly as the operator's path does
    (the same increment: one for probabilities, the vocabulary for logits), so a fresh generator seeded alike reproduces
    the draw through the exact model; a scalar key and a length-one tensor are that row's key; a seed without an offset
    takes the generator's pair (the operator's rule); uint64 keys are read by their bits. Several rows need one key per
    output row: a key shared by every row (a bare generator, scalars, length-one tensors) is refused, since every row
    would draw at the same uniform and identical rows would draw identical tokens; per-row tensors are the caller's. A
    Python key that is not an int of the key's 64 bits (a str, a float, a bool, an int outside ``[-2^63, 2^64)``) is
    refused."""
    from cudnn.sampling.batch_invariant._keys import get_seed_and_offset

    N, M = 1000, 6
    p = weights(M, N, torch.float32, seed=4)
    x = logits(M, N, torch.bfloat16)
    dev = torch.device("cuda", torch.cuda.current_device())
    for fn, inp, inc, fl in ((sample_probs, p, 1, False), (sample_logits, x, N, True)):
        one = inp[1:2].clone()
        g = torch.Generator(device="cuda").manual_seed(11)
        tok = fn(one, generator=g)["samples"]
        g2 = torch.Generator(device="cuda").manual_seed(11)
        seed, offset = get_seed_and_offset(inc, g2, dev)
        ref = DR.draw_reference(one, [seed], [offset], from_logits=fl)
        assert torch.equal(tok.cpu().long(), ref["samples"]) and bool(ref["valid"].all())
        got = fn(one, seed=seed, offset=offset)["samples"]
        assert torch.equal(got, tok)
        got = fn(one, seed=torch.tensor([seed], device="cuda"), offset=torch.tensor([offset], device="cuda"))["samples"]
        assert torch.equal(got, tok)
        g3 = torch.Generator(device="cuda").manual_seed(11)
        got = fn(one, seed=5, generator=g3)["samples"]
        assert torch.equal(got, tok)
        tok2 = fn(one, generator=g)["samples"]  # the generator advanced: another pair
        seed2, offset2 = get_seed_and_offset(inc, g2, dev)
        assert (seed2, offset2) != (seed, offset)
        ref2 = DR.draw_reference(one, [seed2], [offset2], from_logits=fl)
        assert torch.equal(tok2.cpu().long(), ref2["samples"])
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
                fn(inp, **kw)
        assert torch.equal(g_bad.get_state(), state), "a refused call must not advance the generator"
        g_cpu = torch.Generator().manual_seed(1)
        state = g_cpu.get_state()
        with pytest.raises(ValueError, match="generator"):  # a CPU generator reserves no CUDA key: refused before it is read
            fn(one, generator=g_cpu)
        assert torch.equal(g_cpu.get_state(), state)
        for k in ("5", 5.9, True, 2**64 + 5, -(2**64) + 5):  # a Python key is an int in [-2^63, 2^64), never int(k)
            with pytest.raises(ValueError, match="seed"):
                fn(one, seed=k, offset=7)
            with pytest.raises(ValueError, match="offset"):
                fn(one, seed=5, offset=k)
        # the ends of the range are keys, a value from 2^63 read as a uint64 by its bits: 2^64 - 1 keys like -1
        assert torch.equal(fn(one, seed=2**64 - 1, offset=-(2**63))["samples"], fn(one, seed=-1, offset=-(2**63))["samples"])
        s = torch.full((M,), 3, dtype=torch.int64, device="cuda")
        o = torch.arange(M, device="cuda")
        got = fn(inp, seed=s, offset=o)["samples"]
        ref = DR.draw_reference(inp, s.tolist(), o.tolist(), from_logits=fl)
        assert torch.equal(got.cpu().long(), ref["samples"])
    same_rows = p[1:2].expand(M, N).contiguous()  # identical rows with their own keys draw several tokens
    drawn = sample_probs(same_rows, seed=s, offset=o)["samples"]
    assert len(set(drawn.tolist())) > 1
    big = 2**63 + 5
    su = torch.full((M,), big, dtype=torch.uint64, device="cuda")
    ou = torch.full((M,), 2**64 - 3, dtype=torch.uint64, device="cuda")
    tok = sample_probs(p, seed=su, offset=ou)["samples"]
    ref = DR.draw_reference(p, [big] * M, [2**64 - 3] * M)
    assert torch.equal(tok.cpu().long(), ref["samples"])
    with pytest.raises(ValueError, match="length"):
        sample_probs(p, seed=torch.zeros(5, dtype=torch.int64, device="cuda"), offset=ou)
    with pytest.raises(ValueError, match="both"):
        sample_probs(p, seed=su, offset=3)


@pytest.mark.L0
def test_index_gather(sampling_device):
    """``indices[i]`` selects the source row of output ``i`` (one row per CTA); the output takes the indices' dtype, as
    the operator documents; logits with per-row temperatures and the token's log-probability through the gather."""
    N = 1000
    p = weights(5, N, torch.float32)
    ids = torch.tensor([4, 0, 2, 2, 1, 3], device="cuda")
    s, o = keys(6, 11)
    tok = sample_probs(p, indices=ids, seed=s, offset=o)["samples"]
    ref = DR.draw_reference(p[ids], s.tolist(), o.tolist())
    assert tok.dtype == torch.int64 and torch.equal(tok.cpu(), ref["samples"])
    tok32 = sample_probs(p, indices=ids.to(torch.int32), seed=s, offset=o)["samples"]
    assert tok32.dtype == torch.int32 and torch.equal(tok32.long(), tok)
    x = logits(5, N, torch.bfloat16)
    temps = temperatures(6, 11)
    got = logits_draw(x, s, o, temperature=temps, indices=ids, return_logprob=True)
    ref = DR.draw_reference(x[ids], s.tolist(), o.tolist(), from_logits=True, temperature=temps)
    assert torch.equal(got["samples"].cpu().long(), ref["samples"])
    lp_ref = log_probs(x[ids], got["samples"].long(), temps)
    assert same(got["logp"], lp_ref)
    tok = sample_logits(x, indices=ids, seed=s, offset=o)["samples"]
    ref = DR.draw_reference(x[ids], s.tolist(), o.tolist(), from_logits=True)
    assert torch.equal(tok.cpu(), ref["samples"])
    # an index outside the source rows: an invalid output row (token -1, valid False), never row 0's draw
    bad = torch.tensor([4, -1, 2, 5, 1, 3], device="cuda")  # -1 and 5 lie outside the 5 source rows
    tok, ok = sample_probs(p, indices=bad, seed=s, offset=o, return_valid=True)
    ref = DR.draw_reference(p, s.tolist(), o.tolist(), rows=bad.tolist())
    assert ok.tolist() == [True, False, True, False, True, True]
    assert torch.equal(tok.cpu(), ref["samples"]) and torch.equal(ok.cpu(), ref["valid"])
    got = logits_draw(x, s, o, temperature=temps, indices=bad, return_logprob=True)
    assert got["valid"].tolist() == [True, False, True, False, True, True]
    assert int(got["samples"][1]) == -1 and int(got["samples"][3]) == -1
    assert bool(torch.isnan(got["logp"][[1, 3]]).all())
    # a gather from an empty source: every index lies outside the source rows (no launch, nothing is read)
    tok, ok = sample_probs(p[:0], indices=ids, seed=s, offset=o, return_valid=True)
    assert tok.tolist() == [-1] * 6 and not bool(ok.any())
    got = logits_draw(x[:0], s, o, temperature=temps, indices=ids, return_logprob=True)
    assert got["samples"].tolist() == [-1] * 6 and bool(torch.isnan(got["logp"]).all())
    with pytest.raises(ValueError, match="one row per CTA"):
        probs_draw(p, s, o, indices=ids, config=C.LSEConfig(32, 2, 4))


@pytest.mark.L0
def test_invalid_rows_and_validity(sampling_device):
    """A row whose weights do not sum to a positive finite number (all zero, a NaN, an infinite weight, a row of -inf
    logits) is invalid: token -1 and ``valid`` False."""
    g = torch.Generator().manual_seed(13)
    p = torch.rand(5, 300, generator=g)
    p[1] = 0
    p[3, 7] = float("nan")
    p[4, 9] = float("inf")
    p = p.cuda()
    s, o = keys(5, 13)
    tok, ok = sample_probs(p, seed=s, offset=o, return_valid=True)
    assert ok.tolist() == [True, False, True, False, False]
    assert tok[1] == -1 and tok[3] == -1 and tok[4] == -1
    ref = DR.draw_reference(p, s.tolist(), o.tolist())
    assert torch.equal(tok.cpu().long(), ref["samples"]) and torch.equal(ok.cpu(), ref["valid"])
    x = torch.randn(4, 300, generator=g)
    x[1] = float("-inf")
    x[2, 5] = float("nan")
    x = x.cuda()
    tok = sample_logits(x, seed=s[:4], offset=o[:4])["samples"]
    assert tok[1] == -1 and tok[2] == -1 and 0 <= int(tok[0]) < 300 and 0 <= int(tok[3]) < 300
    got = logits_draw(x, s[:4], o[:4], return_logprob=True)
    assert got["valid"].tolist() == [True, False, False, True]
    assert torch.isnan(got["logp"][1]) and torch.isnan(got["logp"][2])
    x[1, 0] = 0.0  # a masked row with one live element draws it
    tok = sample_logits(x[1:2], seed=s[:1], offset=o[:1])["samples"]
    assert int(tok[0]) == 0


@pytest.mark.L1
def test_masked_rows_never_draw_a_masked_token(sampling_device):
    """A masked token is never drawn: the pinned keys that hit a slot-boundary gap on the half-masked rows (without the
    positivity condition the kernel drew the zero-weight slot head), then 2^16 draws of each row through the gather with
    one key per draw -- every token of positive weight, the first 64 equal to the model -- for the weights and for their
    logarithms (masked: ``-inf``) through the logits op; and 40 live tokens of 152064, in bf16."""
    D_ = 1 << 16
    idx = torch.zeros(D_, dtype=torch.int64, device="cuda")
    s = torch.full((D_,), 77, dtype=torch.int64, device="cuda")
    o = torch.arange(D_, device="cuda")
    for N, seed, head in MASKED_HEAD_CASES:
        w = _masked_row(N).cuda()
        tok = sample_probs(w.view(1, N), seed=seed, offset=0)["samples"]
        ref = DR.draw_reference(w.view(1, N), [seed], [0])
        assert int(tok[0]) == int(ref["samples"][0]) and int(tok[0]) != head
        assert float(w[tok[0]]) > 0
        tok = sample_probs(w.view(1, N), indices=idx, seed=s, offset=o)["samples"]
        assert bool((w[tok] > 0).all()), int((w[tok] == 0).sum())
        ref = DR.draw_reference(w.view(1, N), s[:64].tolist(), o[:64].tolist(), rows=[0] * 64)
        assert torch.equal(tok[:64].cpu(), ref["samples"])
        x = torch.where(w > 0, w.log(), torch.full_like(w, float("-inf")))
        tok = sample_logits(x.view(1, N), indices=idx, seed=s, offset=o)["samples"]
        assert bool(torch.isfinite(x[tok]).all())
    live = torch.randperm(N_BIG, generator=torch.Generator().manual_seed(3))[:40]
    w = torch.zeros(N_BIG)
    w[live] = torch.rand(40, generator=torch.Generator().manual_seed(4)) + 0.1
    w = w.to(torch.bfloat16).cuda()
    D2 = 1 << 14
    tok = sample_probs(w.view(1, N_BIG), indices=idx[:D2], seed=s[:D2], offset=o[:D2])["samples"]
    assert bool((w[tok] > 0).all()) and len(set(tok.tolist())) > 30


@pytest.mark.L0
def test_vocabulary_beyond_the_share_bound_is_unsupported(sampling_device):
    """An fp32 row beyond 2^21 has members only above the share bound (a 4096-element crossing pass compiles for minutes
    with tens of GB): the op raises the typed error before any kernel."""
    from cudnn.sampling.batch_invariant._support import BatchInvariantUnsupportedError

    x = torch.rand(1, 2**21 + 256, device="cuda")
    with pytest.raises(BatchInvariantUnsupportedError, match="elements per thread"):
        sample_probs(x, seed=1, offset=2)
    # an explicit configuration beyond the space's load bound is refused before any compile (8192 loads per thread)
    with pytest.raises(ValueError, match="loads per thread"):
        probs_draw(
            torch.rand(1, N_BIG, device="cuda"),
            *keys(1),
            config=C.LSEConfig(32, 1, 1, "reread", 1),
        )


@pytest.mark.L1
def test_distribution_follows_the_weights(sampling_device):
    """2^20 draws of one row through the gather, one key per draw: the token counts follow ``p / S`` by a chi-square
    statistic over the 32 tokens (``< 100``: P ~ 1e-8 under the null at 31 degrees of freedom; a 5 % relative bias on a
    token of probability 0.1 alone contributes ~260), for the weights and for their logarithms through the logits op."""
    N, D_ = 32, 1 << 20
    p = torch.rand(N, generator=torch.Generator().manual_seed(32)) + 0.05
    p[3] = 4.0
    p = p.cuda()
    idx = torch.zeros(D_, dtype=torch.int64, device="cuda")
    seeds = torch.full((D_,), 5, dtype=torch.int64, device="cuda")
    offs = torch.arange(D_, device="cuda")
    expect = (p / p.sum()).double() * D_
    for fn, x in ((sample_probs, p), (sample_logits, p.log())):
        tok = fn(x.view(1, N), indices=idx, seed=seeds, offset=offs)["samples"]
        counts = torch.bincount(tok.long(), minlength=N).double()
        chi2 = float(((counts - expect) ** 2 / expect).sum())
        assert chi2 < 100.0 and int(counts.argmax()) == 3, chi2


@pytest.mark.L0
def test_sm_count_independence(sampling_device):
    """The dispatcher's pick depends on the SM count -- at the cells of ``SM_SPLIT_GRID`` where the live dispatcher's
    picks for the parts' SM counts differ (skipped when none does) -- and the bits do not: every part's pick draws the
    public op's tokens."""
    for N, M in sm_split_cells(DS.draw_config, 2, *SM_SPLIT_GRID):
        p = weights(M, N, torch.bfloat16)
        x = logits(M, N, torch.bfloat16)
        s, o = keys(M, 2)
        ref_p = sample_probs(p, seed=s, offset=o)["samples"]
        ref_x = sample_logits(x, seed=s, offset=o)["samples"]
        for sm in SM_COUNTS:
            got_p = probs_draw(p, s, o, sm_count=sm)["samples"]
            got_x = logits_draw(x, s, o, sm_count=sm)["samples"]
            assert torch.equal(got_p, ref_p) and torch.equal(got_x, ref_x), sm


@pytest.mark.L0
def test_determinism_graph_replay_and_pdl(sampling_device):
    """R1: repeated launches, PDL off and on, and CUDA-graph replay give the same tokens; the captured launches
    synchronise nothing with the host."""
    from cudnn.sampling.batch_invariant.draw_api import draw

    N, M = 4096, 5
    p = weights(M, N, torch.bfloat16)
    x = logits(M, N, torch.bfloat16)
    s, o = keys(M, 7)
    ref_p = sample_probs(p, seed=s, offset=o)["samples"]
    ref_x = sample_logits(x, seed=s, offset=o)["samples"]
    for _ in range(3):
        got_p = sample_probs(p, seed=s, offset=o)["samples"]
        got_x = sample_logits(x, seed=s, offset=o)["samples"]
        assert torch.equal(got_p, ref_p) and torch.equal(got_x, ref_x)
    for pdl in (False, True):
        got_p = draw(p, s, o, enable_pdl=pdl)["samples"]
        got_x = draw(x, s, o, from_logits=True, enable_pdl=pdl)["samples"]
        assert torch.equal(got_p, ref_p) and torch.equal(got_x, ref_x), pdl
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(st):
            sample_probs(p, seed=s, offset=o)
            sample_logits(x, seed=s, offset=o)
            torch.cuda.current_stream().synchronize()
            with torch.cuda.graph(g, stream=st):
                mode = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    tp = sample_probs(p, seed=s, offset=o)["samples"]
                    tx = sample_logits(x, seed=s, offset=o)["samples"]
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
def test_preallocated_outputs(sampling_device):
    """Caller-owned output buffers on the public ops (``out=``, ``logprob_out=``): written in place and returned as given,
    bit for bit the allocating call; an int64 buffer with int64 indices is filled by a cast (the operator's dtype
    contract), an int32 one is the kernel's own output; the contract refused rather than copied; an output that overlaps
    an input as passed refused, also where the call converts the input first; a CUDA graph captured on caller-owned
    buffers replays into them for new logits and keys."""
    N, M = 4096, 5
    x = logits(M, N, torch.bfloat16)
    s, o = keys(M, 21)
    temps = temperatures(M, 21)
    ref_t, ref_lp = sample_logits(x, seed=s, offset=o, temperature=temps, return_logprob=True)
    ob = torch.empty(M, dtype=torch.int32, device="cuda")
    lb = torch.empty(M, dtype=torch.float32, device="cuda")
    res = sample_logits(x, seed=s, offset=o, temperature=temps, out=ob, logprob_out=lb)  # logprob_out implies return_logprob
    t2, l2 = res
    assert t2 is ob and l2 is lb and torch.equal(ob, ref_t) and same(lb, ref_lp)
    w = torch.softmax(x.float(), dim=-1)
    ref_w = sample_probs(w, seed=s, offset=o)["samples"]
    ob2 = torch.empty(M, dtype=torch.int32, device="cuda")
    r = sample_probs(w, seed=s, offset=o, out=ob2)["samples"]
    assert r is ob2 and torch.equal(ob2, ref_w)
    sm = C.device_sm_count(torch.device("cuda"))
    gather = DS.draw_config(N, M, 2, sm).rows_per_cta == 1  # the gather needs one row per CTA
    idx = torch.tensor([0, 2, 2, 4, 1], device="cuda")
    if gather:
        ref_i = sample_logits(x, indices=idx, seed=s, offset=o)["samples"]
        assert ref_i.dtype == torch.int64
        o64 = torch.empty(M, dtype=torch.int64, device="cuda")
        r = sample_logits(x, indices=idx, seed=s, offset=o, out=o64)["samples"]
        assert r is o64 and torch.equal(o64, ref_i)
        o32 = torch.empty(M, dtype=torch.int32, device="cuda")
        r = sample_logits(x, indices=idx, seed=s, offset=o, out=o32)["samples"]
        assert r is o32 and torch.equal(o32.long(), ref_i)
    # the contract: refused, never copied
    with pytest.raises(ValueError, match="dtype"):
        sample_logits(x, seed=s, offset=o, out=lb)
    with pytest.raises(ValueError, match="shape"):
        sample_logits(x, seed=s, offset=o, out=torch.empty(M + 1, dtype=torch.int32, device="cuda"))
    with pytest.raises(ValueError, match="log-probability"):
        probs_draw(w, s, o, logprob_out=lb)  # a log-probability buffer on weights: the value is defined for logits
    # overlap: an output may not overlap the input's storage, nor another output (a dtype view included)
    with pytest.raises(ValueError, match="overlap"):
        sample_logits(x, seed=s, offset=o, out=x.view(-1)[: 2 * M].view(torch.int32))
    with pytest.raises(ValueError, match="overlap"):
        sample_logits(x, seed=s, offset=o, out=lb.view(torch.int32), logprob_out=lb)
    with pytest.raises(ValueError, match="overlap"):  # a key tensor's storage
        sample_logits(x, seed=s, offset=o, out=o.view(torch.int32)[:M])
    t64 = temps.double()  # the caller's temperature as given (the kernel reads its fp32 conversion)
    with pytest.raises(ValueError, match="overlap"):
        sample_logits(x, seed=s, offset=o, temperature=t64, logprob_out=t64.view(torch.float32)[:M])
    # inputs are checked as passed: a one-value seed the call broadcasts into a new tensor and a negative view the call
    # resolves into a copy still overlap the output through the caller's own storage
    keys64 = torch.zeros(M, dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="overlap"):
        sample_logits(x, seed=keys64[:1], offset=o, out=keys64.view(torch.int32)[:M])
    stored = -x  # x's values stored negated; the negative view over them reads x
    with pytest.raises(ValueError, match="overlap"):
        sample_logits(torch._neg_view(stored), seed=s, offset=o, logprob_out=stored.view(-1)[: 2 * M].view(torch.float32))
    if gather:
        # an int64 samples buffer (the gather's dtype contract) overlapping the log-probability buffer, or a one-value seed
        arena = torch.empty(2 * M, dtype=torch.float32, device="cuda")
        with pytest.raises(ValueError, match="overlap"):
            sample_logits(x, indices=idx, seed=s, offset=o, out=arena.view(torch.int64), logprob_out=arena[:M])
        with pytest.raises(ValueError, match="overlap"):
            sample_logits(x, indices=idx, seed=keys64[:1], offset=o, out=keys64)
    # autograd: a buffer saved for backward makes backward raise PyTorch's in-place error; a buffer that requires grad, or
    # an inference tensor outside torch.inference_mode(), is refused (the kernel writes it outside autograd)
    wg = torch.ones(M, device="cuda", requires_grad=True)
    saved = torch.zeros(M, device="cuda")
    loss = (wg * saved).sum()
    sample_logits(x, seed=s, offset=o, temperature=temps, logprob_out=saved)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()
    with pytest.raises(ValueError, match="requires grad"):
        sample_logits(x, seed=s, offset=o, temperature=temps, logprob_out=torch.zeros(M, device="cuda", requires_grad=True))
    with torch.inference_mode():
        inf = torch.empty(M, dtype=torch.int32, device="cuda")
        assert sample_logits(x, seed=s, offset=o, temperature=temps, out=inf)["samples"] is inf
    assert torch.equal(inf, ref_t)
    with pytest.raises(ValueError, match="inference"):
        sample_logits(x, seed=s, offset=o, temperature=temps, out=inf)
    # a CUDA graph on caller-owned buffers: new logits and new keys through the captured addresses
    xin, sin, oin = x.clone(), s.clone(), o.clone()
    tb = torch.empty(M, dtype=torch.int32, device="cuda")
    pb = torch.empty(M, dtype=torch.float32, device="cuda")
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(st):
            sample_logits(xin, seed=sin, offset=oin, temperature=temps, out=tb, logprob_out=pb)
            torch.cuda.current_stream().synchronize()
            with torch.cuda.graph(g, stream=st):
                sample_logits(xin, seed=sin, offset=oin, temperature=temps, out=tb, logprob_out=pb)
        torch.cuda.synchronize()
        x2 = logits(M, N, torch.bfloat16, seed=9)
        s2, o2 = keys(M, 22)
        xin.copy_(x2)
        sin.copy_(s2)
        oin.copy_(o2)
        g.replay()
        torch.cuda.synchronize()
        e_t, e_lp = sample_logits(x2, seed=s2, offset=o2, temperature=temps, return_logprob=True)
        assert torch.equal(tb, e_t) and same(pb, e_lp)
    finally:
        g.reset()


@pytest.mark.L0
def test_gate_runs_once_per_public_call(sampling_device, monkeypatch):
    """Each public draw runs the device and DSL gate once: the class entry's, not once per layer of the call."""
    from cudnn.sampling.batch_invariant import api as sapi

    runs = []
    gate = sapi.check_device
    monkeypatch.setattr(sapi, "check_device", lambda *a, **k: (runs.append(a[1]), gate(*a, **k))[1])
    N, M = 1000, 3
    p = weights(M, N, torch.bfloat16)
    x = logits(M, N, torch.bfloat16)
    s, o = keys(M, 7)
    for call in (
        lambda: sample_probs(p, seed=s, offset=o, return_valid=True),
        lambda: sample_probs(p[:1], seed=3, offset=4),
        lambda: sample_logits(x, seed=s, offset=o, temperature=0.7, return_logprob=True),
        lambda: sample_logits(x, indices=torch.tensor([2, 0], device="cuda"), seed=s[:2], offset=o[:2]),
    ):
        runs.clear()
        call()
        assert runs == ["sample.icdf.v1"], runs


@pytest.mark.L0
def test_shapes_views_and_empty_batches(sampling_device):
    """3-D inputs (tokens of the leading shape), a view into a wider tensor and a strided view (copied: a placement),
    M = 0, the output dtypes, the unsupported dtypes, and more output rows than one launch covers (zero-stride views of
    ``2^32 + 1`` rows and keys) refused before any allocation."""
    from cudnn.sampling.batch_invariant._support import BatchInvariantUnsupportedError

    N = 4096
    s, o = keys(6, 8)
    x3 = weights(6, N, torch.bfloat16).view(2, 3, N)
    t3, v3 = sample_probs(x3, seed=s, offset=o, return_valid=True)
    assert t3.shape == (2, 3) and t3.dtype == torch.int32 and v3.shape == (2, 3) and v3.dtype == torch.bool
    flat = sample_probs(x3.view(6, N), seed=s, offset=o)["samples"]
    assert torch.equal(t3.view(6), flat)
    t3 = sample_logits(x3, seed=s, offset=o)["samples"]
    flat = sample_logits(x3.view(6, N), seed=s, offset=o)["samples"]
    assert torch.equal(t3.view(6), flat)
    wide = weights(6, 2 * N, torch.bfloat16, seed=1)
    for v in (wide[:, :N], wide[:, ::2]):
        got = sample_probs(v, seed=s, offset=o)["samples"]
        want = sample_probs(v.contiguous(), seed=s, offset=o)["samples"]
        assert torch.equal(got, want)
    x0 = torch.empty(0, N, device="cuda", dtype=torch.bfloat16)
    e = torch.empty(0, dtype=torch.int64, device="cuda")
    t0, v0 = sample_probs(x0, seed=e, offset=e, return_valid=True)
    assert t0.shape == (0,) and v0.shape == (0,)
    t0 = sample_logits(x0, seed=e, offset=e)["samples"]
    assert t0.shape == (0,)
    for dt in (torch.float64, torch.int32):
        with pytest.raises(BatchInvariantUnsupportedError, match="sample.icdf"):
            sample_probs(torch.zeros(2, N, device="cuda", dtype=dt), seed=s[:2], offset=o[:2])
    with pytest.raises(ValueError, match="vector width"):  # N = 4100: a 4-element alignment, an 8-element vector
        probs_draw(weights(2, 4100, torch.bfloat16), s[:2], o[:2], config=C.LSEConfig(32, 1, 8))
    huge = torch.zeros(1, 1, device="cuda", dtype=torch.bfloat16).expand(2**32 + 1, 1)
    huge_keys = torch.zeros(1, dtype=torch.int64, device="cuda").expand(2**32 + 1)
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    for draw_fn in (probs_draw, logits_draw):  # one row per CTA, whatever the default picks
        with pytest.raises(BatchInvariantUnsupportedError, match=r"sample\.icdf\.v1.*2\^31 - 1"):
            draw_fn(huge, huge_keys, huge_keys, config=C.parse_config("T32_R1_V1"))
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations


@pytest.mark.L0
def test_refused_calls_copy_allocate_and_import_nothing(sampling_device, monkeypatch):
    """Every refusal comes before any copy, allocation or kernel import: with rows that the call would copy (a stride
    along the vocabulary), a scalar temperature outside FP32's normal range or of another type, a key shared by several
    rows (also on the generic entry) and an ``out`` buffer of another dtype raise their errors while the draw kernel's
    module is blocked, and the allocator sees no allocation."""
    N, M = 4096, 5
    xs = logits(M, 2 * N, torch.bfloat16)[:, ::2]  # rows with a stride along the vocabulary: copied before the launch
    ps = weights(M, 2 * N, torch.float32)[:, ::2]
    s, o = keys(M, 3)
    fp32_out = torch.empty(M, device="cuda")  # the tokens are int32
    refusals = (
        ("FP32", lambda: sample_logits(xs, seed=s, offset=o, temperature=1e100)),
        ("temperature", lambda: sample_logits(xs, seed=s, offset=o, temperature="0.7")),
        ("one key per output row", lambda: sample_probs(ps, seed=3, offset=4)),
        ("one key per output row", lambda: probs_draw(ps, 3, 4)),
        ("dtype", lambda: sample_probs(ps, seed=s, offset=o, out=fp32_out)),
        ("dtype", lambda: logits_draw(xs, s, o, out=fp32_out)),
    )
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "cudnn.sampling.batch_invariant.draw_kernel", None)  # an import of the kernel now fails
        for match, call in refusals:
            allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
            with pytest.raises(ValueError, match=match):
                call()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations, match


@pytest.mark.L0
def test_ops_carry_the_api_marker_and_range_each_launch(sampling_device, monkeypatch):
    """The two draws are marked experimental (``cudnn._api``) under their ``cudnn.ops.sampling`` names; with NVTX ranges
    on, a call is one API range around one kernel range, ``cudnn.kernel.<op>_fwd``."""
    from cudnn import _api

    names = ("from_probs_forward", "from_logits_forward")
    for name in names:
        assert _api.api_info(getattr(cudnn.ops.sampling, name)) == _api.ApiInfo("cudnn.ops.sampling." + name, "experimental")
    events = []
    monkeypatch.setattr(_api, "enabled", True)
    monkeypatch.setattr(_api, "push", lambda name: events.append(("push", name)))
    monkeypatch.setattr(_api, "pop", lambda: events.append(("pop",)))
    # marked at import with the ranges off, so returned unwrapped: mark them again with the ranges on, under the recorded names
    ops = (getattr(cudnn.ops.sampling, n) for n in names)
    probs_op, logits_op = (_api.cudnn_api(stability="experimental", name=_api.api_info(op).name)(inspect.unwrap(op)) for op in ops)
    s, o = keys(3, 5)
    probs_op(weights(3, 1000, torch.float32), batch_invariant=True, seed=s, offset=o)
    logits_op(logits(3, 1000, torch.bfloat16), batch_invariant=True, seed=s, offset=o)
    pushed = [event[1] for event in events if event[0] == "push"]
    assert pushed == [
        "cudnn.ops.sampling.from_probs_forward",
        "cudnn.kernel.sampling_from_probs_fwd",
        "cudnn.ops.sampling.from_logits_forward",
        "cudnn.kernel.sampling_from_logits_fwd",
    ]
    assert len(events) == 2 * len(pushed)


@pytest.mark.L0
@pytest.mark.parametrize("where", ["probs", "logits", "temperature", "seed", "offset", "indices", "out", "logprob_out", "out_int64"])
def test_negative_views_are_read_by_their_logical_values(sampling_device, where):
    """A view carrying PyTorch's negative bit (contiguous, its stored values the negated logical ones) is read by its
    logical values: negative probabilities, logits, temperature, keys and indices give the bits of the resolved tensors;
    a negative ``out`` / ``logprob_out`` view is refused with ``ValueError`` (the kernel, or the int64 gather's copy, would
    store the output's bytes where the view's logical values are negated)."""
    N, M = 1000, 6
    p = weights(M, N, torch.float32, seed=4)
    x = logits(M, N, torch.bfloat16)
    s, o = keys(M, 5)
    temps = temperatures(M, 5)
    idx = torch.tensor([4, 0, 2, 2, 1, 3], device="cuda")

    def neg(t):
        v = torch._neg_view(-t)  # the logical values of t, stored negated
        assert v.is_neg() and v.is_contiguous() and torch.equal(v.resolve_neg(), t)
        return v

    if where == "probs":
        assert_bitwise(sample_probs(neg(p), seed=s, offset=o), sample_probs(p, seed=s, offset=o), where)
    elif where in ("logits", "temperature"):
        xs, ts = (neg(x), temps) if where == "logits" else (x, neg(temps))
        want = sample_logits(x, seed=s, offset=o, temperature=temps, return_logprob=True)
        assert_bitwise(sample_logits(xs, seed=s, offset=o, temperature=ts, return_logprob=True), want, where)
    elif where in ("seed", "offset"):
        got = sample_probs(p, seed=neg(s) if where == "seed" else s, offset=neg(o) if where == "offset" else o)
        assert_bitwise(got, sample_probs(p, seed=s, offset=o), where)
    elif where == "indices":
        assert_bitwise(sample_probs(p[:5], indices=neg(idx), seed=s, offset=o), sample_probs(p[:5], indices=idx, seed=s, offset=o), where)
    elif where == "out":
        with pytest.raises(ValueError, match="negative"):
            sample_probs(p, seed=s, offset=o, out=neg(torch.zeros(M, dtype=torch.int32, device="cuda")))
    elif where == "logprob_out":
        with pytest.raises(ValueError, match="negative"):
            sample_logits(x, seed=s, offset=o, temperature=temps, logprob_out=neg(torch.zeros(M, device="cuda")))
    else:
        with pytest.raises(ValueError, match="negative"):
            sample_probs(p[:5], indices=idx, seed=s, offset=o, out=neg(torch.zeros(M, dtype=torch.int64, device="cuda")))


# ----------------------------------------------------------------------------------------------- FlashInfer parity
#: The parity vocabularies: one block, odd and partial blocks, the production vocabularies, a long odd one; the L0 cells
#: take one vocabulary per dtype (a single-CTA, a long odd and a cluster pick).
PARITY_NS = [64, 300, 1000, 4097, 32000, 151936, 152064, 262208]
PARITY_L0 = {torch.bfloat16: 1000, torch.float16: 4097, torch.float32: 32000}


def _parity_cells():
    return [pytest.param(dt, N, marks=pytest.mark.L0 if PARITY_L0[dt] == N else pytest.mark.L1, id=f"{_DS[dt]}-{N}") for N in PARITY_NS for dt in DT]


def _fi_outputs(names, result):
    """FlashInfer's tuple (or lone tensor) as a dict of the frontend's ``TupleDict`` keys, in the tuple's order."""
    return dict(zip(names, result if isinstance(result, tuple) else (result,), strict=True))


@pytest.mark.parametrize("dtype,N", _parity_cells())
def test_matches_flashinfer_batch_invariant_bitwise(sampling_device, dtype, N):
    """The frontend's ops are FlashInfer's batch-invariant draws bit for bit on the same inputs (built on the CPU):
    tokens and validity for probabilities, through an int64 gather with an index outside the source rows, and tokens and
    the drawn token's log-probability for logits with no, a scalar and a per-row temperature; the ``TupleDict`` keys are
    FlashInfer's tuple order."""
    from test_batch_invariant_sampling_determinism import _flashinfer

    flashinfer, _ = _flashinfer()
    M = 9
    p = weights(M, N, dtype, seed=N)
    x = logits(M, N, dtype, seed=N)
    s, o = keys(M, N)
    temps = temperatures(M, N)
    got = sample_probs(p, seed=s, offset=o, return_valid=True)
    want = flashinfer.sampling.sampling_from_probs(p, seed=s, offset=o, return_valid=True, batch_invariant=True)
    assert_bitwise(got, _fi_outputs(list(got.keys()), want), f"probs {N}")
    idx = torch.tensor([3, 0, M, 8, 8, 1, -1], device="cuda")
    sg, og = keys(idx.numel(), N + 1)
    got = sample_probs(p, indices=idx, seed=sg, offset=og, return_valid=True)
    want = flashinfer.sampling.sampling_from_probs(p, indices=idx, seed=sg, offset=og, return_valid=True, batch_invariant=True)
    assert_bitwise(got, _fi_outputs(list(got.keys()), want), f"probs gather {N}")
    for temperature in (None, 0.7, temps):
        got = sample_logits(x, seed=s, offset=o, temperature=temperature, return_logprob=True)
        want = flashinfer.sampling.sampling_from_logits(x, seed=s, offset=o, batch_invariant=True, temperature=temperature, return_logprob=True)
        assert list(got.keys()) == ["samples", "logp"]
        assert_bitwise(got, _fi_outputs(list(got.keys()), want), f"logits {N} T={type(temperature).__name__}")
    got = sample_logits(x, indices=idx.to(torch.int32), seed=sg, offset=og, temperature=temperatures(idx.numel(), N + 1))
    want = flashinfer.sampling.sampling_from_logits(
        x, indices=idx.to(torch.int32), seed=sg, offset=og, batch_invariant=True, temperature=temperatures(idx.numel(), N + 1)
    )
    assert_bitwise(got, _fi_outputs(list(got.keys()), want), f"logits gather {N}")


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "N",
    [pytest.param(300, marks=pytest.mark.L0), pytest.param(1000, marks=pytest.mark.L0)]
    + [pytest.param(N, marks=pytest.mark.L1) for N in (4097, 32000, 152064)],
)
def test_fingerprints_match_flashinfer(N):
    """The receipts are FlashInfer's: the class names and the fingerprints of both ops, both temperature forms, and every
    dtype form up to 4097 (the dtype enters nothing; the long vocabularies take tens of seconds per fingerprint)."""
    from test_batch_invariant_sampling_determinism import _flashinfer

    _, fi_bi = _flashinfer()
    dtypes = ("bf16", "f16", "f32", torch.float32) if N <= 4097 else ("bf16",)
    for op, forms in (("sampling_from_probs", ({},)), ("sampling_from_logits", ({}, {"temperature": False}, {"temperature": True}))):
        assert CL.class_name(op) == fi_bi.class_name(op)
        for dtype in dtypes:
            for kw in forms:
                assert CL.fingerprint(op, N=N, dtype=dtype, **kw) == fi_bi.fingerprint(op, N=N, dtype=dtype, **kw), (op, N, dtype, kw)
