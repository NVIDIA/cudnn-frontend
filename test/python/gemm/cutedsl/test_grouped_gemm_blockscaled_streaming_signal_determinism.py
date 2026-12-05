# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bitwise determinism of the streaming signal options on the SM100 block-scaled grouped GEMMs, through their wrappers:
N_CHUNK output notify on the MXFP8 quant GEMM (FC2), and the input signal on the MXFP8 SwiGLU GEMM (FC1; stock SF atoms
or ``compact_sfa_sf_warp``) and on the BF16 and MXFP8 dSwiGLU GEMMs (``deterministic=True``).

The options change which cluster runs a tile and when, never the tile math, so the outputs (FC2: BF16 D; FC1: BF16 C
and D; dGLU: D (BF16, or E4M3 with its row and column scales) and dprob) must be raw-byte equal across replays, extra
clusters that stop early or never stop, chunk sizes, producer release orders, neighboring experts and the stock dynamic
scheduler.  The dGLU's trigger variants (``use_pdl``) reject deterministic dprob: their dprob is accumulated atomically,
so it is left out of the byte comparison and checked against the stock dprob within ``ATOMIC_DPROB_TOLERANCE``.

On SM107 the GLU and MXFP8 dGLU cases run the Rubin twins through the same wrappers (stock SF atoms, or the compact rows
in the 128-lane SFA TMEM layout), and the "nvfp4_" variants the NVFP4 recipe on the Rubin GLU; the N_CHUNK cases skip.
The Rubin dGLU takes ``deterministic=True`` as the SM100 one does, so its dprob slots are compared byte for byte too.

Directions: FC2 and FC1 are forward kernels, whose backward is unsupported by contract, not untested; the dGLU is FC1's
backward.  Inputs are quantized once and reused unchanged across every replay, packing and release order.
"""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays, snapshot
from gemm.cutedsl import _streaming_signal_blockscaled as bs
from gemm.cutedsl._streaming_signal_blockscaled import require_sm10x  # noqa: F401  (autouse fixture)

REPLAYS = 3


def run(gemm, problem):
    return gemm(problem)[0]


def case_ids(cases):
    return ["-".join([bs.KIND_IDS[kind], *map(str, rest)]) for kind, *rest in cases]


# ---- N_CHUNK output notify (FC2) ----


@pytest.mark.L0
@pytest.mark.parametrize("one_cta", [False, True], ids=lambda one_cta: f"fprop-mxfp8-{bs.cluster_id(one_cta)}")
@pytest.mark.parametrize("n_and_chunk", [(768, 512), (1024, 256)], ids=["n768_c512", "n1024_c256"])
def test_mxfp8_output_notify_replays_match_dynamic(n_and_chunk, one_cta):
    """Replays on fresh buffers beside concurrent work give the same bytes, which equal the stock dynamic scheduler's,
    whether the extra clusters stop early (one cluster beside the consumer) or never stop."""
    n, chunk = n_and_chunk
    tokens = bs.ROUTINGS["many_experts_64"]
    problem = bs.make_problem("quant", tokens, n, seed=3)
    expected = snapshot(run(bs.stock("quant", len(tokens), one_cta), problem))
    for beside in (1, 1000):
        gemm = bs.notify_gemm(len(tokens), n, chunk, one_cta, beside)
        assert_bitwise(assert_replays(lambda: run(gemm, problem), repeats=REPLAYS), expected, f"{beside} cluster(s) beside the consumer vs stock")


@pytest.mark.L0
def test_mxfp8_output_notify_chunk_size_invariance():
    """The chunk size reorders the tiles only: C = 256, 512 and 1024 (one chunk) give the same bytes."""
    tokens = bs.ROUTINGS["big_expert"]
    problem = bs.make_problem("quant", tokens, 1024, seed=9)
    results = {chunk: snapshot(run(bs.notify_gemm(len(tokens), 1024, chunk), problem)) for chunk in (256, 512, 1024)}
    assert_bitwise(results[512], results[256], "C = 512 vs 256")
    assert_bitwise(results[1024], results[256], "C = 1024 vs 256")


# ---- The input signal (FC1 GLU, dGLU) ----

# Variants (``variant_options``): the signal, with its trigger (the PDL trigger at entry, the GLU's also with its device
# layout), and with compact SFA (SM100: the SF warp; SM107: the 128-lane SFA copy); NVFP4 on the Rubin GLU.
REPLAY_CASES = [("glu", v, r) for v in ("signal", "trigger", "compact_signal", "compact_trigger") for r in ("many_experts_64", "big_expert")]
REPLAY_CASES += [
    (k, v, "many_experts_64")
    for k, v in [("dglu_bf16", "signal"), ("dglu_bf16", "trigger"), ("dglu", "signal"), ("dglu", "trigger"), ("dglu", "compact_signal")]
]
REPLAY_CASES += [("glu", "nvfp4_compact_signal", "many_experts_64"), ("glu", "nvfp4_compact_trigger", "big_expert")]


@pytest.mark.L0
@pytest.mark.parametrize("kind, variant, routing", REPLAY_CASES, ids=case_ids(REPLAY_CASES))
def test_signal_replays_match_dynamic(kind, variant, routing):
    """Every M tile ready: replays on fresh buffers beside concurrent work give the same bytes, which equal the stock
    scheduler's (an atomic dprob: within ``ATOMIC_DPROB_TOLERANCE`` of it)."""
    tokens = bs.ROUTINGS[routing]
    problem = bs.make_problem(kind, tokens, seed=len(routing), recipe=bs.variant_recipe(variant))
    stock = run(bs.stock(kind, len(tokens)), problem)
    gemm = bs.Gemm(kind, len(tokens), **bs.variant_options(kind, problem, variant))
    outputs = {}

    def replay():
        outputs.update(run(gemm, problem))
        return bs.exact(gemm, outputs)

    assert_bitwise(assert_replays(replay, repeats=REPLAYS), snapshot(bs.exact(gemm, stock)), f"{variant} vs stock")
    bs.assert_same_bytes(outputs, stock, f"{variant} vs stock", gemm)


RELEASE_CASES = [("glu", "signal"), ("glu", "trigger"), ("glu", "compact_signal"), ("glu", "compact_trigger")]
RELEASE_CASES += [("dglu_bf16", "signal"), ("dglu", "signal"), ("dglu", "compact_signal")]
RELEASE_CASES += [("glu", "nvfp4_signal"), ("glu", "nvfp4_compact_signal"), ("glu", "nvfp4_compact_trigger")]


@pytest.mark.L0
@pytest.mark.parametrize("kind, variant", RELEASE_CASES, ids=case_ids(RELEASE_CASES))
def test_signal_producer_release_order_invariance(kind, variant):
    """The GEMM starts while every M tile reads not-ready and A (dY) and its scales (SF atoms or compact rows) hold NaN,
    with ``device_layout`` also the expert layout; a producer stream writes each M tile and releases it, in order, in
    reverse and in a seeded random order, over 64 experts.  Every order gives the stock scheduler's bytes (an atomic
    dprob: within ``ATOMIC_DPROB_TOLERANCE`` of them)."""
    gemm, stock, results = bs.producer_case(kind, variant, "many_experts_64")
    expected = snapshot(bs.exact(gemm, stock))
    for order, got in results.items():
        assert_bitwise(snapshot(bs.exact(gemm, got)), expected, f"{order} release vs stock")
        bs.assert_same_bytes(got, stock, f"{order} release vs stock", gemm)


# ---- Batch invariance and claim-slot warm stress, every kernel ----

BATCH_CASES = [("quant", "cluster21"), ("quant", "cluster11"), ("glu", "signal"), ("glu", "trigger"), ("dglu_bf16", "signal"), ("dglu", "signal")]


@pytest.mark.L0
@pytest.mark.parametrize("kind, variant", BATCH_CASES, ids=case_ids(BATCH_CASES))
def test_target_expert_batch_invariance(kind, variant):
    """The target expert's bytes do not depend on what is packed around it: alone, with neighbors, behind empty
    experts, among ragged ones (1, 255, 257 rows), reordered, or duplicated (N_CHUNK: N = 768, chunk 512)."""
    one_cta = variant == "cluster11"
    bank = bs.make_problem(kind, list(bs.BANK_TOKENS.values()), 768 if kind == "quant" else None, seed=1234)
    problems = {name: bs.pack(bank, packing) for name, packing in bs.PACKINGS.items()}
    alone, alone_rows = problems["alone"]
    if kind == "quant":
        gemm = bs.notify_gemm(bs.SLOTS, 768, 512, one_cta)
    else:
        gemm = bs.Gemm(kind, bs.SLOTS, **bs.variant_options(kind, alone, variant))
    stock = bs.exact(gemm, run(bs.stock(kind, bs.SLOTS, one_cta), alone))
    expected = snapshot(bs.select_rows(stock, alone_rows[0]))
    for name, (problem, target_rows) in problems.items():
        out = bs.exact(gemm, run(gemm, problem))
        for copy, rows in enumerate(target_rows):
            assert_bitwise(snapshot(bs.select_rows(out, rows)), expected, f"target in {name} (copy {copy})")


WARM_CASES = [("quant", "n_chunk"), ("glu", "signal"), ("glu", "compact_signal"), ("dglu_bf16", "signal"), ("dglu", "signal"), ("dglu", "compact_signal")]
WARM_CASES += [("glu", "nvfp4_compact_signal")]


@pytest.mark.L1
@pytest.mark.parametrize("kind, variant", WARM_CASES, ids=case_ids(WARM_CASES))
def test_claim_slot_release_warm_stress(kind, variant):
    """The claim slot each cluster broadcasts, and with the SF warp its tile_info slot, are released only after every
    lane read them (consume-then-arrive slot release): back-to-back and shared-memory-poisoned launches of a 5000-row
    expert on 4 clusters (many claims per cluster), every byte against stock.  Any differing byte fails.  The warm-stress
    calibration control (the unsafe twin ring of ``stress_validation``) is not launched in this suite, so by
    ``assert_warm_stress``'s rule a clean run reports a skip (a coverage gap), not a pass."""
    from warm_stress import SENTINEL_BYTE, StressCase, Validation, assert_warm_stress

    clusters, tokens = 4, bs.ROUTINGS["big_expert"]
    problem = bs.make_problem(kind, tokens, seed=13, recipe=bs.variant_recipe(variant))
    assert problem["rows"] == sum(bs.padded(t) for t in tokens), "every output row is written, so the sentinel fill is overwritten"
    stock, _ = bs.stock(kind, len(tokens))(problem)
    if kind == "quant":
        gemm = bs.notify_gemm(len(tokens), problem["n"], 256, clusters=clusters)
    else:
        gemm = bs.Gemm(kind, len(tokens), clusters=clusters, **bs.variant_options(kind, problem, variant))
    workspace = gemm.new_workspace()
    reference = {name: value.contiguous() for name, value in bs.exact(gemm, stock).items()}
    outputs = {name: torch.empty(value.shape, device="cuda", dtype=value.dtype) for name, value in reference.items()}
    dprob = torch.zeros(problem["rows"], device="cuda", dtype=torch.float32)

    def launch():
        """One wrapper call.  The quant GEMM writes the listed D itself (d_tensor); the GLU and dGLU wrappers allocate
        their outputs, which are copied into the listed buffers and then refilled with the sentinel before the allocator
        hands their memory to the next call, so a call that wrote nothing differs from the reference."""
        if gemm.signal:
            gemm.reset(workspace, all_complete=True)
        if kind == "quant":
            gemm.call(problem, workspace, d=outputs["d"])
            return
        dprob.zero_()  # every launch starts from the same zeros
        result = gemm.call(problem, workspace, dprob=dprob)
        for name, value in bs.exact(gemm, gemm.outputs(problem, result)).items():
            outputs[name].copy_(value)
        for value in result.values():
            if value is not None and value is not dprob:
                value.view(torch.uint8).fill_(SENTINEL_BYTE)

    assert_warm_stress(
        StressCase(
            f"{bs.KIND_IDS[kind]} {variant}, 5000-row expert, {clusters} clusters",
            launch=launch,
            outputs=outputs,
            thread_blocks=2 * clusters,
            refills_per_launch=(problem["rows"] // bs.ROWS_ALIGNMENT) * (problem["n"] // 256) // clusters,
            reference=reference,
        ),
        validation=Validation(False, "the calibration control (the unsafe twin ring) is not run in this suite"),
        warm=500,
        poisoned=500,
        budget_s=30.0,
    )
