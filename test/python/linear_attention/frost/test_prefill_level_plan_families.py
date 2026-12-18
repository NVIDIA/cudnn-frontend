# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The levelled plan of the prefills beside GDN's own (GDP's sub-token expansion of it, KDA, GDN-2, Mamba-2): the admission
for each family's chunk size and geometry, and on the device the levelled table as the host form has it, the level words of
every launch, and output and final state bitwise the uncut plan's."""

import importlib
import sys
from typing import NamedTuple

import pytest
import torch

from cudnn import cpp_launcher
from cudnn.frost.device import current_device, multiprocessor_count
from cudnn.linear_attention.frost import engine
from cudnn.linear_attention.frost.common import piece_chain, split_k
from linear_attention.test_la import (
    FWD_TOL,
    STATE_TOL,
    Backend,
    assert_bitwise,
    assert_rms_close,
    clear_caches,
    frost_la_unavailable,
    make_case,
    op_args,
    random_state,
    reference,
    run_fwd,
)

UNWRITTEN = -(1 << 30)  # what a device case leaves in the prologue's tables in front of a call
CELL_HEADS = 48  # heads of a cell, a key head per value head: chains in groups of one


class Family(NamedTuple):
    """One prefill family: its kernel and forward-host modules, the host's compile cache and run function, its chunk size,
    the sequence length of the device cell at its longest (how many sequences the cell has, and of how many chunks, follows
    the part's SM count: :func:`device_cell`) and the extra ``build_cfg`` flags of its level build."""

    prefill: str
    host: str
    cache: str
    run: str
    b_t: int
    cell_tokens: int
    build_flags: dict
    expand: int = 1  # GDP's sub-token expansion: chunks per token block, the unit of the table's borders


FAMILIES = {
    "gdp": Family(
        "cudnn.linear_attention.frost.kernel.gdn_prefill_f16",
        "cudnn.linear_attention.frost.kernel.gdn_warmup_forward_f16",
        "warmup_forward_cache",
        "run_warmup_forward",
        64,
        1024,
        dict(expand_num=3),
        3,
    ),
    "kda": Family(
        "cudnn.linear_attention.frost.kernel.kda_prefill_f16",
        "cudnn.linear_attention.frost.kernel.kda_uncut_forward_f16",
        "uncut_forward_cache",
        "run_uncut_forward",
        16,
        1024,
        dict(l2norm=True, safe_gate=False, gate_scale_log2=0.0, beta_sigmoid=False, allow_neg_eigval=False, log_gate=True),
    ),
    "gdn2": Family(
        "cudnn.linear_attention.frost.kernel.gdn2_prefill_f16",
        "cudnn.linear_attention.frost.kernel.gdn2_uncut_forward_f16",
        "uncut_forward_cache",
        "run_uncut_forward",
        16,
        1024,
        dict(l2norm=True, safe_gate=False, gate_scale_log2=0.0, beta_sigmoid=False, allow_neg_eigval=False, beta_guard=False),
    ),
    "mamba2": Family(
        "cudnn.linear_attention.frost.kernel.mamba2_prefill_f16",
        "cudnn.linear_attention.frost.kernel.mamba2_warmup_forward_f16",
        "warmup_forward_cache",
        "run_warmup_forward",
        128,
        2048,
        dict(),
    ),
}
GATED = ("kda", "gdn2")  # the families whose build takes a gate dtype in front of the flags


def modules(variant):
    family = FAMILIES[variant]
    return pytest.importorskip(family.prefill), pytest.importorskip(family.host)


def build(variant, **kwargs):
    """The family's ``build_cfg`` over a bf16 io, an fp32 state, 128 x 128 (d_v 64 for Mamba-2), seeded and stored."""
    import cutlass

    prefill, _ = modules(variant)
    family = FAMILIES[variant]
    flags = dict(
        use_initial_state=True, store_final_state=True, enable_checkpoints=False, max_active_clusters=152, d_k=128, d_v=64 if variant == "mamba2" else 128
    )
    flags.update(family.build_flags)
    flags.update(kwargs)
    args = (cutlass.BFloat16, cutlass.Float32, cutlass.Float32) if variant in GATED else (cutlass.BFloat16, cutlass.Float32)
    return prefill.build_cfg(*args, **flags)


def facts(variant, sequences, chunks, heads=CELL_HEADS, heads_key=CELL_HEADS, sms=152, **changes):
    """The admission's facts of an in-place bf16 batch of ``sequences`` sequences of ``chunks`` chunks of the family's tokens."""
    family = FAMILIES[variant]
    base = dict(
        io_name="bfloat16",
        dim_k=128,
        dim_v=64 if variant == "mamba2" else 128,
        heads_out=heads,
        heads_key=heads_key,
        num_seqs=sequences,
        rows=sequences * chunks * family.b_t // family.expand,
        b_t=family.b_t,
        num_sm=sms,
        compute_capability=(10, 0),
        expand_num=family.expand,
    )
    return engine.LevelFacts(**dict(base, **changes))


def device_cell(prefill, variant, sms):
    """``(sequences, chunks)`` of the family's device cell on a part of ``sms`` SMs: the fewest sequences the admission takes
    on ``CELL_HEADS`` heads, each of the family's ``cell_tokens`` tokens -- or, where that many would pass
    ``LENGTH_RULE_PIECE_TOKENS`` in all, of the whole chunks that stay inside it: a longer batch chains under
    ``batch_invariant``, and the device cases compare with that call as the uncut plan.  The count follows the part because
    a fixed batch is under one wave on a part with more SMs than the batch has tiles, where the admission refuses it for its
    shape.  Two at least, so the uneven-lengths case has a token to move between sequences; the scan ends at the largest
    batch the order table holds, and a part on which nothing up to there is admitted fails the test."""
    family = FAMILIES[variant]
    for sequences in range(2, split_k.ORDER_CAPACITY // CELL_HEADS + 1):
        tokens = min(family.cell_tokens, piece_chain.LENGTH_RULE_PIECE_TOKENS // sequences // family.b_t * family.b_t)
        chunks = tokens * family.expand // family.b_t
        if chunks and engine.level_plan_refusal(prefill, facts(variant, sequences, chunks, sms=sms)) is None:
            return sequences, chunks
    raise AssertionError(f"{variant}: no batch of sequences of up to {family.cell_tokens} tokens on {CELL_HEADS} heads takes the levelled table on {sms} SMs")


def cell_lengths(variant):
    """The sequence lengths of the family's device cell on the device at hand."""
    prefill, _ = modules(variant)
    family = FAMILIES[variant]
    sequences, chunks = device_cell(prefill, variant, multiprocessor_count(current_device()))
    return [chunks * family.b_t // family.expand] * sequences


ADMITTED = {
    "gdp": ((4, 48), (7, 48), (11, 48)),
    "kda": ((4, 64), (7, 64), (11, 64)),
    "gdn2": ((4, 64), (7, 64), (11, 64)),
    "mamba2": ((4, 16), (16, 8), (4, 32)),
}
REFUSED_BY_COST = {"gdp": ((6, 6),), "kda": ((6, 8),), "gdn2": ((6, 8),), "mamba2": ((4, 8), (6, 2), (11, 8))}


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("variant", list(FAMILIES))
def test_admission_in_the_familys_chunks(variant):
    """Partial last waves take the levelled table at both head layouts where the model's gain clears the margin; a batch under
    one wave is refused for its shape, the cells where the hand-over outweighs the levelling by cost, and the facts that
    name another scheme, a tail, two buffers or a checkpoint refuse it."""
    prefill, _ = modules(variant)
    family = FAMILIES[variant]
    b_t = family.b_t
    for sequences, chunks in ADMITTED[variant]:
        assert engine.level_plan_refusal(prefill, facts(variant, sequences, chunks)) is None, (sequences, chunks)
        assert engine.level_plan_refusal(prefill, facts(variant, sequences, chunks, heads_key=16)) is None, (sequences, chunks)
    for sequences, chunks in REFUSED_BY_COST[variant]:
        assert engine.level_plan_refusal(prefill, facts(variant, sequences, chunks)) == "cost", (sequences, chunks)
        assert not split_k.level_plan_pays(sequences * CELL_HEADS, chunks, 152, 1, b_t)
    assert engine.level_plan_refusal(prefill, facts(variant, 3, ADMITTED[variant][0][1])) == "shape"
    sequences, chunks = ADMITTED[variant][0]
    for change, reason in (
        (dict(scheme="dv_split"), "scheme"),
        (dict(scheme="chain"), "scheme"),
        (dict(scheme="warmup"), "scheme"),
        (dict(batch_invariant=True), "batch_invariant"),
        (dict(ragged_pieces=True), "tail"),
        (dict(state_in_place=False), "state"),
        (dict(folded_seed=True), "state"),
        (dict(checkpoints=True), "checkpoints"),
        (dict(rows=sequences * chunks * b_t // family.expand + 1), "lengths"),
        (dict(heads_key=5), "heads"),
    ):
        assert engine.level_plan_refusal(prefill, facts(variant, sequences, chunks, **change)) == reason, change


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("variant", list(FAMILIES))
def test_level_form_and_build(variant):
    """The level form: the coalesced state I/O's geometry for the BT = 16 kernels, every geometry for Mamba-2's scalar rows.
    A level build carries its group, a plain build does not, and a level build without a stored final state does not build."""
    import cutlass

    prefill, _ = modules(variant)
    assert prefill.level_plan_form(cutlass.BFloat16, 128, 128)
    if variant in GATED:
        assert prefill.level_plan_form(cutlass.Float16, 64, 64)
        assert not prefill.level_plan_form(cutlass.BFloat16, 48, 128) and not prefill.level_plan_form(cutlass.BFloat16, 128, 96)
        assert engine.level_plan_refusal(prefill, facts(variant, *ADMITTED[variant][0], dim_k=48)) == "level_plan_form"
    level = build(variant, level_plan=True, level_group=3)
    assert level.level_plan and level.level_group == 3
    plain = build(variant)
    assert not plain.level_plan and plain.level_group == 1
    with pytest.raises(ValueError, match="level_plan"):
        build(variant, level_plan=True, store_final_state=False)
    with pytest.raises(ValueError, match="level_plan"):
        build(variant, level_plan=True, enable_checkpoints=True)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("variant", list(FAMILIES))
def test_device_cell_is_levelled_at_every_sm_count(variant):
    """The device cell at every SM count from two sequences' tiles to past the widest part the engines serve: the admission
    takes a batch there, the ``batch_invariant`` plan of that batch does not chain, and its table cuts chains at more than
    one share border -- more rows than tiles and more than one level word set."""
    prefill, _ = modules(variant)
    family = FAMILIES[variant]
    for sms in range(2 * CELL_HEADS, 257):
        sequences, chunks = device_cell(prefill, variant, sms)
        tokens = sequences * chunks * family.b_t // family.expand
        rule = dict(num_seqs=sequences, heads_out=CELL_HEADS, num_sm=sms, total_tokens=tokens, b_t=family.b_t, cadence_tokens=0, expand_num=family.expand)
        assert piece_chain.choose_pieces(batch_invariant=True, **rule)[0] == 0, (sms, sequences, chunks)
        parts, order = split_k.level_table(sequences * CELL_HEADS, chunks, sms, 1, family.expand)
        assert len(parts) > sequences * CELL_HEADS and sum(entry > 0 for entry in order) > 1, (sms, sequences)


# ---------------------------------------------------------------------------------------------------------------------------
# the device
# ---------------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def frost(monkeypatch, request):
    """``(backend, built, regions)`` for the variant: the FROST backend, the prefill configs the test's calls build and, per
    call, what the prologue left in the regions the forward host was handed (the item count, the work items, the order
    entries, the scheduler words).  The count, the work items and the order entries read ``UNWRITTEN`` in front of every
    call, so a region shows what that call's prologue wrote."""
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    family = FAMILIES[request.param]
    prefill, host = modules(request.param)
    built, regions = [], []
    real_build_cfg = prefill.build_cfg
    real_run = getattr(host, family.run)

    def build_cfg(*args, **kwargs):
        cfg = real_build_cfg(*args, **kwargs)
        built.append(cfg)
        return cfg

    def run(compiled, *rest, **buffers):
        for name in ("work_count", "work_items", "level_order"):
            if buffers.get(name) is not None:
                torch.from_dlpack(buffers[name]).fill_(UNWRITTEN)
        torch.cuda.synchronize()
        real_run(compiled, *rest, **buffers)
        torch.cuda.synchronize()

        def words(name):
            return None if buffers.get(name) is None else torch.from_dlpack(buffers[name]).clone().cpu()

        regions.append({name: words(name) for name in ("work_count", "work_items", "level_order", "scheduler")})

    monkeypatch.setattr(prefill, "build_cfg", build_cfg)
    monkeypatch.setattr(host, family.run, run)
    monkeypatch.setattr(host, family.cache, {})
    monkeypatch.setattr(cpp_launcher, "HOT_CALLS", sys.maxsize)
    clear_caches()
    yield Backend("frost"), built, regions
    clear_caches()


def device_table(regions, case):
    """The last call's ``(item count, parts, order entries, scheduler words past the tickets)`` as the prologue wrote them:
    every row and order entry below the count, and nothing at or above it."""
    last = regions[-1]
    count = int(last["work_count"][0])
    assert 0 <= count <= last["work_items"].shape[0]
    for name in ("work_items", "level_order"):
        if last[name] is not None:
            assert not bool((last[name][:count] == UNWRITTEN).any()), f"{name}: a row below the item count {count} was not written"
            assert bool((last[name][count:] == UNWRITTEN).all()), f"{name}: a row at or above the item count {count} was written"
    rows = last["work_items"][:count].tolist()
    parts = [(row[0] * case.HO + row[1], row[2], row[3]) for row in rows]
    order = None if last["level_order"] is None else last["level_order"][:count].tolist()
    return count, parts, order, last["scheduler"][split_k.LEVEL_WORD_BASE :].tolist()


def in_place(backend, case, packed, **kw):
    """The op in place on a copy of ``packed``: ``(o, state)``."""
    state = packed.clone()
    o, final_state = run_fwd(backend, case, initial_state=state, output_final_state=True, overwrite_initial_state=True, **kw)
    assert final_state is state
    torch.cuda.synchronize()
    return o, state


@pytest.mark.L0
@pytest.mark.parametrize("frost", list(FAMILIES), indirect=True)
def test_levelled_plan_keeps_the_uncut_plans_bytes(frost, request):
    """The family's cell in place (the sequences of :func:`device_cell` on 48 heads: a partial last wave the cost model admits
    on the part).  The levelled build is made and the prologue writes the levelled table -- both tables as the host form has
    them, chains cut at more than one share border -- every level word a row sets reads the lanes of compute group 1 behind
    the launch in the first bank, any other bank (the exact launch of a steep pair) is untouched, and output and final state
    are bitwise the uncut plan's (the two-buffer call under ``batch_invariant``, which refuses the levelled table and the
    tail) and agree with the fp64 reference."""
    backend, built, regions = frost
    variant = request.node.callspec.params["frost"]
    family = FAMILIES[variant]
    sms = multiprocessor_count(current_device())
    lengths = cell_lengths(variant)
    chunks = lengths[0] * family.expand // family.b_t
    case = make_case(variant, torch.bfloat16, seq_lens=lengths, H=CELL_HEADS, lo=0.9)
    packed = random_state(case)
    o_off, fs_off = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True, batch_invariant=True)
    torch.cuda.synchronize()
    assert not any(cfg.level_plan for cfg in built)
    count_off, _, order_off, _ = device_table(regions, case)
    assert count_off == case.N * case.HO and order_off is None
    o_on, fs_on = in_place(backend, case, packed)
    level = [cfg for cfg in built if cfg.level_plan]
    assert level and all(cfg.level_group == 1 for cfg in level)
    count, parts, order, words = device_table(regions, case)
    host_parts, host_order = split_k.level_table(case.N * case.HO, chunks, sms, 1, family.expand)
    assert (count, parts, order) == (len(host_parts), host_parts, host_order)
    lanes = level[0].threads_per_warp * len(level[0].compute_group_1_warp_ids)
    setters = {entry for entry in host_order if entry > 0}
    assert count > case.N * case.HO and len(setters) > 1, "the cell cuts chains at more than one share border"
    assert words[:sms] == [lanes if word in setters else 0 for word in range(sms)]
    assert words[sms:] == [0] * (len(words) - sms), "no steep tile: the exact launch's bank is untouched"
    assert_bitwise(f"o[{variant}, level plan]", o_on, o_off)
    assert_bitwise(f"final_state[{variant}, level plan]", fs_on, fs_off)
    o_ref, fs_ref = reference(case, initial_state=packed)
    assert_rms_close("o", o_on, o_ref, FWD_TOL[case.dtype])
    assert_rms_close("final_state", fs_on, fs_ref, STATE_TOL[case.dtype])


@pytest.mark.L0
@pytest.mark.parametrize("frost", list(FAMILIES), indirect=True)
def test_uneven_chunk_counts_take_the_uncut_table(frost, request):
    """Sequences whose token rows agree but whose chunk counts do not: the admission lays the levelled table out, the device's
    vote refuses it, the uncut table runs under the level build and output and final state are bitwise the uncut plan's
    (the two-buffer call under ``batch_invariant``)."""
    backend, built, regions = frost
    variant = request.node.callspec.params["frost"]
    family = FAMILIES[variant]
    lengths = cell_lengths(variant)
    lengths[0] += 1
    lengths[1] -= 1
    case = make_case(variant, torch.bfloat16, seq_lens=lengths, H=CELL_HEADS, lo=0.9)
    packed = random_state(case)
    o_off, fs_off = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True, batch_invariant=True)
    torch.cuda.synchronize()
    o_on, fs_on = in_place(backend, case, packed)
    assert any(cfg.level_plan for cfg in built)
    count, parts, order, words = device_table(regions, case)
    assert count == case.N * case.HO and all(entry == 0 for entry in order) and all(word == 0 for word in words)
    expected = sorted((b * case.HO + h, 0, -(-(length * family.expand) // family.b_t)) for b, length in enumerate(lengths) for h in range(case.HO))
    assert sorted(parts) == expected
    assert_bitwise(f"o[{variant}, uneven]", o_on, o_off)
    assert_bitwise(f"final_state[{variant}, uneven]", fs_on, fs_off)


def bound_forward(backend, case, seed, final):
    """The family's forward seeded from ``seed`` with the final state bound to ``final`` (the in-place op binds the seed
    buffer itself): ``o``."""
    variant = case.variant
    run = getattr(importlib.import_module(f"cudnn.linear_attention.ops.{variant}"), f"run_{variant}_fwd")
    kw = dict(initial_state=seed, output_final_state=True, final_state_out=final, plan_name=backend.plan(variant))
    scale = case.K**-0.5
    if variant == "mamba2":
        q, k, v, g, cu, a, dt_bias = op_args(case)
        return run(v, g, a, k, (q.float() * scale).to(q.dtype), cu, dt_bias=dt_bias, **kw)[0]
    return run(*op_args(case), scale, **kw)[0]


@pytest.mark.L0
@pytest.mark.parametrize("frost", list(FAMILIES), indirect=True)
def test_two_state_buffers_run_the_uncut_build(frost, request):
    """The family's cell with the final state bound to another buffer than the seed: a cut tile's second item would start
    from the seed buffer, which its first item did not write.  The engine runs the uncut build then, over one item per
    sequence and head, and leaves the seed as it was; with one buffer bound for both it runs the level build, with the
    uncut build's bytes."""
    backend, built, regions = frost
    variant = request.node.callspec.params["frost"]
    case = make_case(variant, torch.bfloat16, seq_lens=cell_lengths(variant), H=CELL_HEADS, lo=0.9)
    packed = random_state(case)

    def forward(two_buffers):
        seed = packed.clone()
        final = torch.zeros_like(seed) if two_buffers else seed
        builds = len(built)
        o = bound_forward(backend, case, seed, final)
        torch.cuda.synchronize()
        assert_bitwise("seed", seed, packed if two_buffers else final)
        return o, final, [cfg.level_plan for cfg in built[builds:]]

    o_off, final_off, level_two = forward(True)
    assert not any(level_two) and device_table(regions, case)[0] == case.N * case.HO
    o_one, final_one, level_one = forward(False)
    assert any(level_one) and device_table(regions, case)[0] > case.N * case.HO
    assert_bitwise(f"o[{variant}, one buffer]", o_one, o_off)
    assert_bitwise(f"final_state[{variant}, one buffer]", final_one, final_off)
