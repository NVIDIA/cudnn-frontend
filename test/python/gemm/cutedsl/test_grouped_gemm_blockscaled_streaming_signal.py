# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Streaming signal options of the SM100 block-scaled grouped GEMMs, through their wrappers: N_CHUNK output notify on
the MXFP8 quant GEMM (FC2, ``grouped_gemm_quant_wrapper_sm100``); the input signal on the MXFP8 SwiGLU GEMM (FC1,
``grouped_gemm_glu_wrapper_sm100``), with stock SF atoms or ``compact_sfa_sf_warp``, and on the BF16 and MXFP8 dSwiGLU
GEMMs (``grouped_gemm_dglu_wrapper_sm100``).  On SM107 the quant, GLU and MXFP8 dGLU cases run the Rubin twins through
the same wrappers (stock SF atoms, or the compact rows in the 128-lane SFA TMEM layout).  The "nvfp4_" variants run the
NVFP4 recipe on the Rubin GLU only.

The options reorder tiles, wait and count; they never change the tile math, so every output must be raw-byte equal to
the stock dynamic scheduler's.  Input direction: the producer writes A (dY) and its scales, then releases ``signal[t] =
t`` for the 256-row M tile t (SFA atom rows 2t and 2t + 1, or the compact rows); until then they hold NaN, so a tile read
early carries NaN into D.  Output direction: a concurrent consumer copies each N chunk the moment ``signal[u] == u``; a
chunk published before its rows are in global memory carries the NaN prefill into that copy.

Replays, producer release orders, batch invariance and claim-slot warm stress are in the determinism file.  L0 keeps
one case per behaviour; the remaining shapes, routings and cluster shapes are L1.  The wrappers' checks of the
caller-owned workspace and of the option combinations they reject are at the end.
"""

import os

import pytest
import torch

from gemm.cutedsl import _streaming_signal_blockscaled as bs
from gemm.cutedsl._streaming_signal_blockscaled import require_sm10x  # noqa: F401  (autouse fixture)
from gemm.cutedsl.test_grouped_gemm_streaming_signal import skip_unless_sm10x

# ---- N_CHUNK output notify (FC2) ----

# (D columns N, N chunk C): whole chunks; N < C (one chunk); N == C; a partial last chunk (columns 512..767).
OUTPUT_CHUNKS = {"n1024_c256": (1024, 256), "n768_c1024": (768, 1024), "n768_c768": (768, 768), "n768_c512": (768, 512)}
# (clusters beside the consumer, one CTA, N and chunk, routing): every chunk shape at both cluster shapes and both
# beside counts, every routing at both cluster shapes.  1 cluster beside the consumer: the extras stop early; 1000: never.
NOTIFY_CASES = [
    (1, False, "n768_c512", "many_experts_64"),
    (1, True, "n1024_c256", "uneven"),
    (1000, False, "n768_c1024", "uneven"),
    (1000, True, "n768_c768", "uneven"),
    (1, False, "n768_c768", "big_expert"),
    (1000, True, "n768_c512", "big_expert"),
    (1, True, "n768_c1024", "many_experts_64"),
    (1000, False, "n1024_c256", "big_expert"),
]


@pytest.mark.parametrize(
    "clusters_beside_consumer, one_cta, n_and_chunk, routing",
    bs.levels(NOTIFY_CASES, NOTIFY_CASES[:3], lambda beside, one_cta, chunk, routing: f"{beside}-{bs.cluster_id(one_cta)}-{chunk}-{routing}"),
)
def test_mxfp8_output_notify_publishes_every_chunk(clusters_beside_consumer, one_cta, n_and_chunk, routing):
    """Every chunk is published (``signal[u] == u``) and D equals the stock dynamic scheduler's bytes."""
    n, chunk = OUTPUT_CHUNKS[n_and_chunk]
    tokens = bs.ROUTINGS[routing]
    problem = bs.make_problem("quant", tokens, n, seed=3)
    stock, _ = bs.stock("quant", len(tokens), one_cta)(problem)
    gemm = bs.notify_gemm(len(tokens), n, chunk, one_cta, clusters_beside_consumer)
    out, workspace = gemm(problem)
    torch.cuda.synchronize()
    bs.assert_same_bytes(out, stock, "N_CHUNK")
    assert bs.chunk_signal(gemm, workspace).tolist() == list(range(len(range(0, n, chunk))))


@pytest.mark.L0
def test_mxfp8_output_notify_matches_float_reference():
    """An independent check of the bytes compared above: D is within 2e-2 of a float32 reference computed from the
    dequantized E4M3 codes and E8M0 scales (partial last chunk, an empty expert, a one-row expert)."""
    tokens = bs.ROUTINGS["uneven"]
    problem = bs.make_problem("quant", tokens, 768, seed=3)
    out, _ = bs.notify_gemm(len(tokens), 768, 512)(problem)
    torch.testing.assert_close(out["d"].float(), bs.quant_reference(problem)[: bs.valid_rows(problem)], atol=2e-2, rtol=2e-2)


# The consumer is the GEMM's PDL dependent on its stream (the contract's topology: a consumer on another stream could take
# an SM a not-yet-resident GEMM cluster needs).  full_grid: the GEMM takes every cluster, so the consumer overlaps only
# once extras stop early; spare_sms: the GEMM leaves SMs free, so the consumer overlaps either way.  The GEMM is the PDL
# dependent of its own reset (waits for it at entry), except with caller_reset, where the caller resets signal[].
# Every topology with both beside counts and both cluster shapes; L0 keeps one cluster beside the consumer, where a chunk
# published early is read soonest.
CONSUMER_CASES = [
    ("full_grid", 1, False),
    ("spare_sms", 1, True),
    ("caller_reset", 1, True),
    ("full_grid", 1000, True),
    ("spare_sms", 1000, False),
    ("caller_reset", 1000, False),
]
SPARE_CLUSTERS = 4


@pytest.mark.parametrize(
    "topology, clusters_beside_consumer, one_cta",
    bs.levels(CONSUMER_CASES, CONSUMER_CASES[:3], lambda topology, beside, one_cta: f"{topology}-{beside}-{bs.cluster_id(one_cta)}"),
)
def test_mxfp8_output_notify_consumer_reads_each_published_chunk(topology, clusters_beside_consumer, one_cta):
    """A consumer kernel copies chunk u's D words as soon as it acquires ``signal[u] == u``, while the GEMM still runs.
    Each copy equals the final D, so no chunk was published before every row of it was in global memory."""
    from cutlass.utils import HardwareInfo

    n, chunk = 1024, 256
    tokens = bs.ROUTINGS["many_experts_64"]
    problem = bs.make_problem("quant", tokens, n, seed=5)
    stock, _ = bs.stock("quant", len(tokens), one_cta)(problem)
    caller_reset = topology == "caller_reset"
    clusters = HardwareInfo().get_max_active_clusters(1 if one_cta else 2)
    gemm = bs.notify_gemm(
        len(tokens),
        n,
        chunk,
        one_cta,
        clusters_beside_consumer,
        caller_reset=caller_reset,
        clusters=None if topology == "full_grid" else clusters - SPARE_CLUSTERS,
        use_pdl=not caller_reset,
    )
    rows = bs.valid_rows(problem)
    words, begins = bs.chunk_words(rows, n, chunk)
    stream = torch.cuda.Stream()
    for attempt in range(2):
        # D is the caller's NaN-filled buffer (d_tensor), so a chunk copied before its rows were stored differs.
        d = torch.full((problem["rows"], n), float("nan"), device="cuda", dtype=torch.bfloat16)
        workspace = gemm.new_workspace()
        signal = bs.chunk_signal(gemm, workspace)
        consume, copied, late = bs.chunk_consumer(signal, d, words, begins, use_pdl=True)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            if caller_reset:
                signal.fill_(-1)
            gemm.call(problem, workspace, stream, d=d)
            consume(stream)
        torch.cuda.synchronize()
        missing = bs.missing_chunks(late)
        assert not missing, f"attempt {attempt}: {missing}"
        bs.assert_same_bytes({"d": d[:rows]}, stock, f"attempt {attempt}")
        final = d.view(torch.int32).view(-1)
        early = torch.count_nonzero(copied[words.long()] != final[words.long()]).item()
        assert early == 0, f"attempt {attempt}: {early} of {words.numel()} D words read at publication differ from the final D"
        assert signal.tolist() == list(range(begins.numel() - 1))


@pytest.mark.L0
def test_chunk_consumer_reports_unpublished_chunks(monkeypatch):
    """The consumer above gives up on a chunk whose ``signal[u]`` never reaches u: it reports the chunk with the last value
    it read and copies none of its words, so a notification that regresses fails the check instead of hanging it."""
    monkeypatch.setattr(bs, "CONSUMER_TIMEOUT_S", 0.2)
    monkeypatch.setattr(bs, "_CONSUMERS", {})  # compiled with the short deadline, not cached for the GEMM tests
    rows, n, chunk = 64, 1024, 256
    d = torch.randn(rows, n, device="cuda").to(torch.bfloat16)  # finite, so no copied word reads -1
    words, begins = bs.chunk_words(rows, n, chunk)
    # Chunk 1 is never published; chunk 3's entry holds another chunk's index.
    signal = torch.tensor([0, -1, 2, 5], device="cuda", dtype=torch.int32)
    consume, copied, late = bs.chunk_consumer(signal, d, words, begins)
    consume(torch.cuda.current_stream())
    torch.cuda.synchronize()
    assert late.tolist() == [bs.PUBLISHED, -1, bs.PUBLISHED, 5]
    missing = bs.missing_chunks(late)
    assert "chunks [1, 3] not published" in missing and "last values read [-1, 5]" in missing, missing
    src = d.view(torch.int32).view(-1)
    for u in range(begins.numel() - 1):
        index = words[begins[u] : begins[u + 1]].long()
        expected = src[index] if u in (0, 2) else torch.full_like(src[index], -1)
        assert torch.equal(copied[index], expected), f"chunk {u}"


@pytest.mark.L0
def test_mxfp8_output_notify_rejects_invalid():
    """N_CHUNK counts BF16 D's bulk stores only: a static scheduler, an E4M3 D with its SFD, discrete weights and other
    cluster shapes are rejected at construction, and the wrapper rejects amax."""
    problem = bs.make_problem("quant", [256, 256, 0, 0])
    discrete = bs.discrete_weights(problem)
    for options, message in (
        (dict(use_dynamic_sched=False), "use_dynamic_sched"),
        (dict(d_dtype=torch.float8_e4m3fn, norm_const_tensor=torch.ones(1, device="cuda")), "BF16 D"),
        (discrete, "dense weights"),
        (dict(cluster_shape_mn=(4, 1)), "cluster"),
        (dict(generate_amax=True), "generate_amax=False"),
    ):
        gemm = bs.notify_gemm(4, 1024, 256, **options)
        with pytest.raises(ValueError, match=message):
            gemm.call(problem, gemm.new_workspace())


NO_ROWS_CASES = [("quant", "cluster21"), ("glu", "trigger"), ("quant", "cluster11"), ("glu", "signal")]


@pytest.mark.parametrize("kind, variant", bs.levels(NO_ROWS_CASES, NO_ROWS_CASES[:2], lambda kind, variant: f"{bs.KIND_IDS[kind]}-{variant}"))
def test_with_no_rows_exits(kind, variant):
    """A GEMM with no rows exits; N_CHUNK publishes nothing (signal[] keeps its reset value)."""
    problem = bs.make_problem(kind, [0, 0, 0, 0])
    if kind == "quant":
        gemm = bs.notify_gemm(4, 1024, 256, variant == "cluster11")
    else:
        gemm = bs.Gemm(kind, 4, **bs.variant_options(kind, problem, variant))
    _, workspace = gemm(problem)
    torch.cuda.synchronize()
    if kind == "quant":
        assert bs.chunk_signal(gemm, workspace).tolist() == [-1] * 4


# ---- The input signal (FC1 GLU, dGLU) ----

# (kind, variant, routing) beside the replay determinism cases (64 experts, a 5000-row expert): the uneven routing (an
# empty and a one-row expert), the compact SF warp on the stock dynamic scheduler, the entry trigger alone, and
# 64 small experts on the signal scheduler (batch openings that publish several batches).  The dGLU's trigger variants
# (use_pdl) accumulate dprob atomically.
MATCH_CASES = [
    ("glu", "signal", "uneven"),
    ("glu", "trigger", "uneven"),
    ("glu", "compact", "big_expert"),
    ("glu", "compact", "many_experts_64"),
    ("glu", "compact", "uneven"),
    ("glu", "compact_signal", "uneven"),
    ("glu", "compact_trigger", "uneven"),
    ("glu", "entry", "uneven"),
    ("dglu_bf16", "entry", "uneven"),
    ("dglu", "entry", "uneven"),
    ("dglu_bf16", "signal", "big_expert"),
    ("dglu_bf16", "trigger", "uneven"),
    ("dglu", "signal", "uneven"),
    ("dglu", "trigger", "big_expert"),
    ("dglu", "compact_signal", "big_expert"),
    ("dglu", "compact_trigger", "uneven"),
    ("glu", "signal", "small_experts_64"),
    ("glu", "compact_signal", "small_experts_64"),
    ("dglu_bf16", "signal", "small_experts_64"),
    ("dglu", "signal", "small_experts_64"),
    ("dglu", "compact_signal", "small_experts_64"),
    ("glu", "nvfp4_signal", "uneven"),
    ("glu", "nvfp4_compact", "uneven"),
    ("glu", "nvfp4_compact", "big_expert"),
    ("glu", "nvfp4_compact_trigger", "uneven"),
    ("glu", "nvfp4_compact_signal", "small_experts_64"),
]
MATCH_L0 = [
    ("glu", "trigger", "uneven"),
    ("glu", "compact", "big_expert"),
    ("glu", "entry", "uneven"),
    ("dglu_bf16", "entry", "uneven"),
    ("dglu", "entry", "uneven"),
    ("dglu", "compact_trigger", "uneven"),
    ("glu", "signal", "small_experts_64"),
    ("dglu_bf16", "signal", "small_experts_64"),
    ("dglu", "signal", "small_experts_64"),
    ("glu", "nvfp4_compact", "uneven"),
]


@pytest.mark.parametrize("kind, variant, routing", bs.levels(MATCH_CASES, MATCH_L0, lambda kind, variant, routing: f"{bs.KIND_IDS[kind]}-{variant}-{routing}"))
def test_signal_matches_dynamic(kind, variant, routing):
    """Every M tile ready at launch: the outputs equal the stock dynamic scheduler's bytes (an atomic dprob within
    ``ATOMIC_DPROB_TOLERANCE``)."""
    tokens = bs.ROUTINGS[routing]
    problem = bs.make_problem(kind, tokens, seed=len(routing), recipe=bs.variant_recipe(variant))
    expected, _ = bs.stock(kind, len(tokens))(problem)
    gemm = bs.Gemm(kind, len(tokens), **bs.variant_options(kind, problem, variant))
    got, _ = gemm(problem)
    torch.cuda.synchronize()
    bs.assert_same_bytes(got, expected, f"{kind} {variant}", gemm)
    assert not bs.has_nan(got)


# (kind, variant, K): several compact SFA boxes per tile (SM107; MXFP8: 4 K tiles of 128 per box; NVFP4: 2 K tiles of
# 256), so boxes are handed to the MMA within a tile as well as across tiles; on SM100 the SF warp's longer K loop.
LONG_K_CASES = [("glu", "compact", 1536), ("dglu", "compact_signal", 2048), ("glu", "nvfp4_compact_signal", 2560)]


@pytest.mark.parametrize("kind, variant, k", bs.levels(LONG_K_CASES, LONG_K_CASES, lambda kind, variant, k: f"{bs.KIND_IDS[kind]}-{variant}-k{k}"))
def test_compact_sfa_long_k_matches_dynamic(kind, variant, k):
    """Compact SFA over 12 to 16 K tiles: the outputs equal the stock dynamic scheduler's bytes."""
    tokens = bs.ROUTINGS["uneven"]
    problem = bs.make_problem(kind, tokens, k=k, seed=k, recipe=bs.variant_recipe(variant))
    expected, _ = bs.stock(kind, len(tokens))(problem)
    gemm = bs.Gemm(kind, len(tokens), **bs.variant_options(kind, problem, variant))
    got, _ = gemm(problem)
    torch.cuda.synchronize()
    bs.assert_same_bytes(got, expected, f"{kind} {variant} K = {k}", gemm)
    assert not bs.has_nan(got)


@pytest.mark.L0
def test_compact_sfa_gate_then_up_matches_dynamic():
    """Compact SFA with the gate_then_up GLU layout (MXFP8 takes an E4M3 D there): the outputs equal the stock dynamic
    scheduler's bytes in that layout."""
    tokens = bs.ROUTINGS["uneven"]
    problem = bs.make_problem("glu", tokens, seed=2)
    layout = dict(glu_layout="gate_then_up", d_dtype=torch.float8_e4m3fn)
    expected, _ = bs.Gemm("glu", len(tokens), **layout)(problem)
    gemm = bs.Gemm("glu", len(tokens), compact_sfa_sf_warp=True, **layout)
    got, _ = gemm(problem)
    torch.cuda.synchronize()
    bs.assert_same_bytes(got, expected, "glu compact gate_then_up", gemm)
    assert not bs.has_nan(got)


@pytest.mark.L0
def test_compact_sfa_tmem_layout_bit_reaches_d(monkeypatch):
    """SM107 negative control: the compact rows sit in TMEM in the 128-lane SFA layout, which the MMA reads only with the
    instruction descriptor's SFA layout bit (26) set.  The same GEMM with that bit cleared reads them as the stock
    layout, and its D differs from the stock bytes, so the byte comparisons above see a wrong SFA layout.  NVFP4 only:
    with the bit cleared the MXFP8 kernel faults (misaligned shared address) instead of returning a D.  The wrapper's
    caches are swapped for empty ones, so the cleared-bit GEMM is compiled here and never reused."""
    import cutlass
    from cudnn.gemm.cutedsl.grouped.glu import api as glu_api
    from cudnn.gemm.cutedsl.grouped.glu.moe_blockscaled_grouped_gemm_glu_rubin import BlockScaledMoEGroupedGemmGluKernel

    if not bs.is_rubin():
        pytest.skip("the 128-lane SFA TMEM layout is SM107's")
    tokens = bs.ROUTINGS["uneven"]
    problem = bs.make_problem("glu", tokens, seed=5, recipe="nvfp4")
    expected, _ = bs.stock("glu", len(tokens))(problem)
    layout_bit_set = BlockScaledMoEGroupedGemmGluKernel._compact_sfa_idesc
    monkeypatch.setattr(BlockScaledMoEGroupedGemmGluKernel, "_compact_sfa_idesc", lambda self: cutlass.Int32(layout_bit_set(self)) & ~(1 << 26))
    monkeypatch.setattr(glu_api, "_cache_of_GroupedGemmGluSm100Objects", {})
    monkeypatch.setattr(glu_api, "_glu_wrapper_memo", {})
    got, _ = bs.Gemm("glu", len(tokens), compact_sfa_sf_warp=True)(problem)
    torch.cuda.synchronize()
    assert not torch.equal(got["d"].view(torch.int16), expected["d"].view(torch.int16)), "nvfp4: D is the stock bytes without the SFA layout bit"


@pytest.mark.L0
def test_dglu_signal_without_column_outputs():
    """The MXFP8 dGLU input signal with ``generate_d_col=False`` (the kernel gets ``sfd_col_tensor=None``): no
    column-quantized D or scales, and the row outputs equal the stock scheduler's bytes with the column outputs."""
    tokens = bs.ROUTINGS["uneven"]
    problem = bs.make_problem("dglu", tokens, seed=2)
    expected, _ = bs.stock("dglu", len(tokens))(problem)
    gemm = bs.Gemm("dglu", len(tokens), generate_d_col=False, **bs.variant_options("dglu", problem, "signal"))
    workspace = gemm.new_workspace()
    gemm.reset(workspace, all_complete=True)
    result = gemm.call(problem, workspace)
    torch.cuda.synchronize()
    assert result["d_col_tensor"] is None and result["sfd_col_tensor"] is None
    got = gemm.outputs(problem, result)
    assert set(got) == set(expected) - {"d_col", "sfd_col"}
    bs.assert_same_bytes(got, {name: expected[name] for name in got}, "dglu signal without column outputs", gemm)
    assert not bs.has_nan(got)


POISON_CASES = [
    ("glu", "a", False, "mxfp8"),
    ("glu", "sfa", False, "mxfp8"),
    ("glu", "sfa", True, "mxfp8"),
    ("dglu_bf16", "a", False, "mxfp8"),
    ("dglu", "a", False, "mxfp8"),
    ("dglu", "sfa", False, "mxfp8"),
    ("dglu", "sfa", True, "mxfp8"),
    ("glu", "sfa", False, "nvfp4"),
    ("glu", "sfa", True, "nvfp4"),
]


@pytest.mark.L0
@pytest.mark.parametrize(
    "kind, late, compact, recipe",
    POISON_CASES,
    ids=[f"{bs.KIND_IDS[k]}-late_{late}{'-compact' * c}{'-nvfp4' * (r == 'nvfp4')}" for k, late, c, r in POISON_CASES],
)
def test_poison_reaches_d(kind, late, compact, recipe):
    """The detector works: with A (dY) codes, SFA atoms or compact SFA rows poisoned, the stock scheduler's D (or its
    scales) holds NaN, so the producer tests see an early read of any of them.  NVFP4 codes have no NaN, so there the
    scales carry it."""
    tokens = bs.ROUTINGS["uneven"]
    problem = bs.make_problem(kind, tokens, seed=1, recipe=recipe)
    bs.poison_inputs(problem, late)
    out, _ = bs.Gemm(kind, len(tokens), compact_sfa_sf_warp=compact)(problem)
    torch.cuda.synchronize()
    assert bs.has_nan({name: out[name] for name in ("d", "sfd_row") if name in out}), f"poisoned {late} left D finite"


@pytest.mark.L1
@pytest.mark.parametrize("kind", ["glu", "dglu"], ids=bs.KIND_IDS.get)
def test_signal_waits_for_producer_big_expert(kind):
    """The determinism file's producer cases on an expert of several batches (5000 rows): every release order gives the
    stock bytes."""
    _, expected, results = bs.producer_case(kind, "signal", "big_expert")
    for order, got in results.items():
        bs.assert_same_bytes(got, expected, f"{order} release")


def rejected(kind, compact, problem):
    """(wrapper keywords, exception, message) of the rejected input-signal calls of ``kind``."""
    if compact:
        one_cta = dict(mma_tiler_mn=(128, 256), cluster_shape_mn=(1, 1))
        if bs.is_rubin():
            # The Rubin GLU also takes NVFP4, but takes MXFP8 rows only with an FP8 D; the Rubin dGLU is MXFP8 only
            # (``test_input_signal_rejects_invalid`` adds an NVFP4 dGLU problem).
            options = [one_cta] + ([] if kind == "dglu" else [dict(d_dtype=torch.bfloat16)])
        else:
            options = [one_cta]
        return [(dict(compact_sfa_sf_warp=True, **extra), ValueError, "compact_sfa_sf_warp") for extra in options]
    signal = dict(streaming_signal_capacity=4)
    discrete = bs.discrete_weights(problem)
    cases = [
        (dict(signal, use_dynamic_sched=False), ValueError, "use_dynamic_sched"),
        (dict(signal, **discrete), ValueError, "dense weights"),
    ]
    if kind != "dglu_bf16":  # the BF16 dGLU wrapper takes no (4, 1) cluster with any option
        cases.append((dict(signal, cluster_shape_mn=(4, 1)), ValueError, "cluster"))
    if kind == "glu":
        return cases + [(dict(device_layout=True), ValueError, "device_layout")]
    # The forward GLU's device layout is not a dGLU option.
    return cases + [(dict(signal, device_layout=True), TypeError, "device_layout")]


REJECT_CASES = [("glu", False), ("glu", True), ("dglu_bf16", False), ("dglu", False), ("dglu", True)]


@pytest.mark.L0
@pytest.mark.parametrize("kind, compact", REJECT_CASES, ids=[f"{bs.KIND_IDS[k]}{'-compact' * c}" for k, c in REJECT_CASES])
def test_input_signal_rejects_invalid(kind, compact):
    problem = bs.make_problem(kind, [256, 256, 0, 0])
    for options, error, message in rejected(kind, compact, problem):
        gemm = bs.Gemm(kind, 4, **options)
        workspace = gemm.new_workspace()
        if workspace is not None:
            gemm.reset(workspace, all_complete=True)
        with pytest.raises(error, match=message):
            gemm.call(problem, workspace)
    if kind == "glu" and compact:
        # K = 384 is a whole number of SF atoms but not of the SF warp's 4-K-tile loads (on SM107, NVFP4: of the 512-deep
        # boxes of 2 K tiles).
        problem = bs.make_problem("glu", [256, 0, 0, 0], k=384, recipe="nvfp4" if bs.is_rubin() else "mxfp8")
        with pytest.raises(Exception, match="K % 512"):
            bs.Gemm("glu", 4, compact_sfa_sf_warp=True).call(problem)
    if kind == "dglu" and compact and bs.is_rubin():
        problem = bs.make_problem("dglu", [256, 256, 0, 0], recipe="nvfp4", require=False)
        with pytest.raises(ValueError, match="compact_sfa_sf_warp"):
            bs.Gemm("dglu", 4, compact_sfa_sf_warp=True).call(problem)


@pytest.mark.L0
def test_pdl_rejected_behind_helper_kernel():
    """use_pdl relaxes the dependency on the launch right before the GEMM, which waits for it only at exit.  When that
    launch is the GEMM's own helper_kernel (discrete B descriptors, dynamic claim counter reset) the GEMM would read
    them unsynchronized: rejected at construction where the constructor can tell, else (the GLU and quant GEMMs, whose
    helper also depends on ``scheduler_counter``) at trace time.  The input signal and the quant GEMM's own N_CHUNK
    reset keep use_pdl.  On SM107 the quant, GLU and dGLU are the Rubin twins."""
    for kind in ("glu", "dglu_bf16", "dglu", "quant"):
        problem = bs.make_problem(kind, [256, 256, 0, 0])
        discrete = bs.discrete_weights(problem)
        with pytest.raises(ValueError, match="helper_kernel"):
            bs.Gemm(kind, 4, use_pdl=True, **discrete).call(problem)
        if kind != "quant":
            # The dynamic scheduler with no scheduler_counter: the helper resets the claim counter.
            with pytest.raises(ValueError, match="helper_kernel"):
                bs.Gemm(kind, 4, use_pdl=True).call(problem)
            out, _ = bs.Gemm(kind, 4, streaming_signal_capacity=problem["rows"] // bs.ROWS_ALIGNMENT, use_pdl=True)(problem)
            assert not bs.has_nan({"d": out["d"]})
    problem = bs.make_problem("quant", [256, 256, 0, 0])
    with pytest.raises(ValueError, match="helper_kernel"):
        bs.Gemm("quant", 4, use_pdl=True).call(problem)
    gemm = bs.notify_gemm(4, 1024, 256, caller_reset=True, use_pdl=True)
    with pytest.raises(ValueError, match="helper_kernel"):
        gemm.call(problem, gemm.new_workspace())
    out, _ = bs.notify_gemm(4, 1024, 256, use_pdl=True)(problem)
    assert not bs.has_nan(out)


# ---- The wrappers' checks of the caller-owned workspace and of the option combinations ----


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["glu", "dglu_bf16", "dglu", "quant"], ids=bs.KIND_IDS.get)
def test_wrapper_checks_streaming_signal_workspace(kind):
    """The caller owns the signal workspace and the wrapper only checks it: required with its option and refused
    without it; a CUDA uint8 tensor, contiguous, at least the kernel-free helper's ``total_bytes`` and 128-byte
    aligned.  Never allocated, so a wrong one is a ValueError before any launch."""
    problem = bs.make_problem(kind, [256, 256, 0, 0], **({"n": 1024} if kind == "quant" else {}))
    if kind == "quant":
        gemm, option = bs.notify_gemm(4, 1024, 256), "streaming_output_notify"
    else:
        gemm, option = bs.Gemm(kind, 4, streaming_signal_capacity=problem["rows"] // bs.ROWS_ALIGNMENT), "streaming_signal_capacity"
    nbytes = gemm.workspace_bytes()
    good = torch.zeros(nbytes + 128, device="cuda", dtype=torch.uint8)
    for workspace, message in (
        (None, f"{option} requires a caller-owned streaming_signal_workspace"),
        (good.cpu(), "CUDA uint8"),
        (good.view(torch.int32), "CUDA uint8"),
        (torch.zeros(nbytes, 2, device="cuda", dtype=torch.uint8)[:, 0], "contiguous"),
        (good[: nbytes - 4], f"needs {nbytes}"),
        (good[1 : nbytes + 1], "128-byte aligned"),
    ):
        with pytest.raises(ValueError, match=message):
            gemm.call(problem, workspace)
    with pytest.raises(ValueError, match=f"without {option}"):
        bs.stock(kind, 4).call(problem, good)
    if kind != "quant":
        # The capacity covers A's allocated rows: ceil(rows / 256) signal[] entries at least.
        short = bs.Gemm(kind, 4, streaming_signal_capacity=problem["rows"] // bs.ROWS_ALIGNMENT - 1)
        with pytest.raises(ValueError, match=f"streaming_signal_capacity=1 does not cover a_tensor's {problem['rows']} allocated rows"):
            short.call(problem, good)
    # The workspace is the caller's: a call reads and writes it, never resizes or replaces it.
    if kind != "quant":
        gemm.reset(good, all_complete=True)
    gemm.call(problem, good)
    torch.cuda.synchronize()


@pytest.mark.L0
def test_wrappers_reject_unsupported_streaming_options():
    """What the wrappers reject before compiling: use_pdl with anything they would enqueue ahead of the GEMM (the quant
    amax, the dGLU dbias and deterministic dprob slots), N_CHUNK with amax, and every option on the BF16 GLU backend
    (NotImplementedError)."""
    from cudnn import grouped_gemm_glu_wrapper_sm100

    problem = bs.make_problem("quant", [256, 256, 0, 0])
    with pytest.raises(ValueError, match="generate_amax=False"):
        bs.Gemm("quant", 4, use_pdl=True, generate_amax=True).call(problem)
    problem = bs.make_problem("dglu", [256, 256, 0, 0])
    with pytest.raises(ValueError, match="generate_dbias"):
        bs.Gemm("dglu", 4, use_pdl=True, generate_dbias=True).call(problem)
    with pytest.raises(ValueError, match="deterministic dprob"):
        bs.Gemm("dglu", 4, use_pdl=True, deterministic=True).call(problem)
    # The BF16 GLU backend takes no streaming option.
    bf16_problem = bs.bf16.make_problem([256, 256, 0, 0], 1024, bs.HIDDEN)
    capacity = bf16_problem["rows"] // bs.ROWS_ALIGNMENT
    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import streaming_signal_workspace_offsets

    workspace = torch.zeros(
        streaming_signal_workspace_offsets(streaming_signal_capacity=capacity, num_experts=4)["total_bytes"], device="cuda", dtype=torch.uint8
    )
    common = bf16_glu_kwargs(bf16_problem)
    for options in (
        dict(streaming_signal_capacity=capacity, streaming_signal_workspace=workspace),
        dict(use_pdl=True),
        dict(launch_pdl_dependents_at_entry=True),
        dict(device_layout=True),
    ):
        with pytest.raises(NotImplementedError, match="BF16 GLU backend"):
            grouped_gemm_glu_wrapper_sm100(**common, **options)


@pytest.mark.L0
def test_rubin_wrapper_streaming_options():
    """The SM107 (Rubin) wrappers take the input signal on the GLU and dGLU twins and N_CHUNK with its PDL options on the
    quant twin, and reject, naming them, the options a twin does not take (the dGLU's ``device_layout``).  The option
    table is checked on any GPU."""
    from cudnn.gemm.cutedsl.grouped.backend_utils import RUBIN_STREAMING_OPTION_NAMES, reject_rubin_streaming_options

    glu = {name: True for name in RUBIN_STREAMING_OPTION_NAMES["glu"]}
    reject_rubin_streaming_options(glu, "glu")
    reject_rubin_streaming_options({name: glu[name] for name in RUBIN_STREAMING_OPTION_NAMES["dglu"]}, "dglu")
    reject_rubin_streaming_options(dict(streaming_output_notify=object(), use_pdl=True, launch_pdl_dependents_at_entry=True), "quant")
    with pytest.raises(NotImplementedError, match="device_layout: the streaming options are not supported on Rubin"):
        reject_rubin_streaming_options(dict(streaming_signal_capacity=4, device_layout=True), "dglu")
    with pytest.raises(NotImplementedError, match="streaming_signal_capacity: the streaming options are not supported on Rubin"):
        reject_rubin_streaming_options(dict(streaming_signal_capacity=4, use_pdl=True), "quant")


def bf16_glu_kwargs(problem):
    """The BF16 GLU wrapper's keywords for a ``bs.bf16`` problem."""
    return dict(
        a_tensor=problem["a"],
        sfa_tensor=None,
        padded_offsets=problem["offsets"].clone(),
        alpha_tensor=problem["alpha"],
        b_tensor=problem["b"],
        prob_tensor=problem["prob"].view(-1),
        use_dynamic_sched=True,
    )


def record_executed_plans(monkeypatch, kind):
    """From now on, record the implementation object each ``kind`` wrapper call executes: the plan the call compiled, or
    the one it took from its cache.  Returns the list the records are appended to."""
    if kind == "glu":
        from cudnn.gemm.cutedsl.grouped.glu._blockscaled_api import GroupedGemmGluBlockScaledAPI as implementation
    elif kind == "dglu_bf16":
        from cudnn.gemm.cutedsl.grouped.dglu._bf16_api import GroupedGemmDgluBf16API as implementation
    else:
        from cudnn.gemm.cutedsl.grouped.dglu._blockscaled_api import GroupedGemmDgluBlockScaledAPI as implementation
    executed, execute = [], implementation.execute

    def recording_execute(self, *args, **kwargs):
        executed.append(self)
        return execute(self, *args, **kwargs)

    monkeypatch.setattr(implementation, "execute", recording_execute)
    return executed


def cached_plan(kind, implementation):
    """The API object the ``kind`` wrapper cached around ``implementation``: what a repeat call of that geometry executes.
    Found by identity, since several cached plans can share the backend and ``streaming_signal_capacity``."""
    from cudnn.gemm.cutedsl.grouped.dglu.api import _cache_of_GroupedGemmDgluSm100Objects
    from cudnn.gemm.cutedsl.grouped.glu.api import _cache_of_GroupedGemmGluSm100Objects

    cache = _cache_of_GroupedGemmGluSm100Objects if kind == "glu" else _cache_of_GroupedGemmDgluSm100Objects
    plans = [api for api in cache.values() if api._implementation is implementation]
    assert len(plans) == 1, f"{len(plans)} cached {kind} plans execute the recorded implementation"
    return plans[0]


# The capacity test's second geometry: another D width, with the same backend and capacity as the first.
OTHER_N = {"glu": 512, "dglu_bf16": 1024, "dglu": 1024}


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["glu", "dglu_bf16", "dglu"], ids=bs.KIND_IDS.get)
def test_streaming_signal_capacity_covers_allocated_rows(kind, monkeypatch):
    """The capacity covers A's allocated rows: at least ceil(a_tensor rows / 256) ``signal[]`` entries, from A's M
    extent, not the routed rows (``padded_offsets[-1]``).  One entry short is a ValueError before any launch, even with
    its matching workspace (whose bytes follow the declared capacity, so the workspace check alone passes): through the
    wrapper, and through the cached plan a call executed, run with a larger A than it was compiled for.  The exact value
    is accepted.  The rejections launch nothing, so no GPU wait can hang."""
    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import check_streaming_signal_capacity

    for rows, required in ((512, 2), (513, 3)):
        a = torch.empty(rows, 0)
        for capacity in (None, required, required + 1):
            check_streaming_signal_capacity(capacity, a)
        for capacity in (required - 1, float(required), True):
            with pytest.raises(ValueError, match=f"cover a_tensor's {rows} allocated rows"):
                check_streaming_signal_capacity(capacity, a)

    # 512 allocated rows, 256 of them routed: the routed rows' capacity (1) is one entry short.
    problem = bs.make_problem(kind, [256, 256, 0, 0])
    capacity = -(-problem["rows"] // bs.ROWS_ALIGNMENT)
    routed = dict(problem, offsets=torch.full_like(problem["offsets"], bs.ROWS_ALIGNMENT))
    short = bs.Gemm(kind, 4, streaming_signal_capacity=capacity - 1)
    with pytest.raises(ValueError, match=f"streaming_signal_capacity={capacity - 1} does not cover a_tensor's {problem['rows']} allocated rows"):
        short.call(routed, short.new_workspace())

    executed = record_executed_plans(monkeypatch, kind)
    exact = bs.Gemm(kind, 4, streaming_signal_capacity=capacity)

    def run(p):
        """One wrapper call on ``p``; returns its workspace and the implementation it executed."""
        executed.clear()
        out, workspace = exact(p)
        torch.cuda.synchronize()
        assert not bs.has_nan({"d": out["d"]})
        assert len(executed) == 1, f"{len(executed)} {kind} implementations executed"
        return workspace, executed[0]

    _, used = run(problem)
    # Another plan of the same backend and capacity (a different D width), then the first geometry again: the repeat
    # call reuses the first plan, which is the one checked below, not the plan cached last.
    _, other = run(bs.make_problem(kind, [256, 256, 0, 0], n=OTHER_N[kind]))
    assert other is not used
    if kind == "glu":
        # The GLU cache also holds BF16 GLU plans (another test's, or this one), which have no capacity: the lookup
        # must skip them.
        from cudnn import grouped_gemm_glu_wrapper_sm100
        from cudnn.gemm.cutedsl.grouped.backend_utils import GroupedGemmBackend
        from cudnn.gemm.cutedsl.grouped.glu.api import _cache_of_GroupedGemmGluSm100Objects

        grouped_gemm_glu_wrapper_sm100(**bf16_glu_kwargs(bs.bf16.make_problem([256, 256, 0, 0], 1024, bs.HIDDEN)))
        torch.cuda.synchronize()
        assert any(api.backend is GroupedGemmBackend.BF16 for api in _cache_of_GroupedGemmGluSm100Objects.values())
    workspace, repeat = run(problem)
    assert repeat is used

    # That plan, executed with 256 more rows of A and the workspace of its own (now one short) capacity.
    plan = cached_plan(kind, used)
    a = torch.cat([problem["a"], problem["a"][: bs.ROWS_ALIGNMENT]])
    message = f"streaming_signal_capacity={capacity} does not cover a_tensor's {a.shape[0]} allocated rows"
    with pytest.raises(ValueError, match=message):
        if kind == "glu":
            plan.execute(a, None, None, None, problem["offsets"], problem["alpha"], streaming_signal_workspace=workspace)
        else:
            plan.execute(a, problem["c"], None, None, None, problem["offsets"], problem["alpha"], problem["beta"], None, None, workspace=workspace)


# ---- The operands' GPU, not the current one ----

#: (operand GPU, current GPU) capabilities: SM107 operands with an SM100 current, and the reverse.
OPERAND_GPUS = {"sm107-operands": ((10, 7), (10, 0)), "sm100-operands": ((10, 0), (10, 7))}


class CompiledOnly(Exception):
    """Raised by the recorded compile when a test stops before the launch."""


@pytest.fixture
def operand_gpu_not_current(monkeypatch):
    """Operands on one GPU while a GPU of another architecture is current (test_utils.OperandGpuNotCurrent: the real
    GPU holds the operands, a fake second ordinal is current).  The block-scaled GLU, dGLU and quant compiles also build
    the kernel object, whose constructor checks the kernel options, and record its class in ``gpus.kernels``; with
    ``stop=True`` the compile then raises CompiledOnly (nothing is launched)."""
    from test_utils import OperandGpuNotCurrent
    from cudnn.gemm.cutedsl.grouped.dglu import api as dglu_api
    from cudnn.gemm.cutedsl.grouped.dglu._blockscaled_api import GroupedGemmDgluBlockScaledAPI
    from cudnn.gemm.cutedsl.grouped.glu import api as glu_api
    from cudnn.gemm.cutedsl.grouped.glu._blockscaled_api import GroupedGemmGluBlockScaledAPI
    from cudnn.gemm.cutedsl.grouped.quant import api as quant_api

    def install(operand, current, stop=False):
        quant_class = quant_api.GroupedGemmQuantSm100
        quant_compile, quant_kernel_instance = quant_class.compile, quant_class._kernel_instance
        classes = [GroupedGemmGluBlockScaledAPI, GroupedGemmDgluBlockScaledAPI]
        gpus = OperandGpuNotCurrent(monkeypatch, operand, current, [*classes, quant_class], [glu_api, dglu_api, quant_api])
        gpus.kernels = []
        # The quant API is the public class itself, so its own compile (and device scope) runs; only the dense kernel
        # compile it ends in is recorded.
        recorded_quant = quant_class.compile
        monkeypatch.setattr(quant_class, "compile", quant_compile)

        def kernel_instance(api):
            kernel = quant_kernel_instance(api)
            gpus.kernels.append(api._kernel)
            if stop:
                raise CompiledOnly
            return kernel

        monkeypatch.setattr(quant_class, "_kernel_instance", kernel_instance)
        monkeypatch.setattr(quant_class, "_compile_dense", lambda api, *args: recorded_quant(api))
        for api_class in classes:

            def compile(api, recorded=api_class.compile):
                api._kernel_instance()
                gpus.kernels.append(api._kernel)
                if stop:
                    raise CompiledOnly
                recorded(api)

            monkeypatch.setattr(api_class, "compile", compile)
        return gpus

    return install


def operand_gpu_call(kind, problem, compact):
    """The wrapper and its keywords for ``problem`` (``bs.Gemm.call``'s, without a stream: current_stream=None takes
    the default stream; the dGLU deterministic; the quant GEMM with N_CHUNK, use_pdl and the dependents at entry)."""
    from cudnn import grouped_gemm_dglu_wrapper_sm100, grouped_gemm_glu_wrapper_sm100, grouped_gemm_quant_wrapper_sm100
    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import streaming_output_notify_offsets

    device = problem["a"].device
    kwargs = dict(
        a_tensor=problem["a"],
        sfa_tensor=bs.scales(problem, problem["a_exp"] if compact else problem["sfa"]),
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        prob_tensor=problem["prob"].view(-1),
        b_tensor=problem["b"],
        sfb_tensor=bs.scales(problem, problem["sfb"]),
        sf_vec_size=bs.SF_VEC_SIZES[problem["recipe"]],
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vector_f32=True,
        use_dynamic_sched=True,
    )
    if kind == "quant":
        notify = bs.notify_config(problem["n"], 256)
        workspace = torch.zeros(streaming_output_notify_offsets(streaming_output_notify=notify)["total_bytes"], device=device, dtype=torch.uint8)
        kwargs.update(
            d_dtype=torch.bfloat16,
            generate_amax=False,
            streaming_output_notify=notify,
            streaming_signal_workspace=workspace,
            use_pdl=True,
            launch_pdl_dependents_at_entry=True,
        )
        return grouped_gemm_quant_wrapper_sm100, kwargs
    kwargs["compact_sfa_sf_warp"] = compact
    if problem["recipe"] == "mxfp8":
        kwargs["norm_const_tensor"] = torch.ones(1, device=device, dtype=torch.float32)
    if kind == "glu":
        kwargs.update(c_dtype=torch.bfloat16, d_dtype=torch.bfloat16, generate_c=True, act_func="swiglu")
        return grouped_gemm_glu_wrapper_sm100, kwargs
    kwargs.update(
        c_tensor=problem["c"],
        beta_tensor=problem["beta"],
        dprob_tensor=torch.zeros(problem["rows"], device=device, dtype=torch.float32),
        d_dtype=torch.float8_e4m3fn,
        act_func="dswiglu",
        deterministic=True,
    )
    return grouped_gemm_dglu_wrapper_sm100, kwargs


def operand_gpu_case(kind, operand):
    """(problem, compact) of a case: the GLU with compact SFA rows (NVFP4 on SM107 operands: the Rubin GLU only; MXFP8
    on SM100), the dGLU and the quant GEMM with MXFP8 and stock SF atoms."""
    if kind == "glu":
        return bs.make_problem("glu", [256, 0], recipe="nvfp4" if operand == (10, 7) else "mxfp8", require=False), True
    return bs.make_problem(kind, [256, 0]), False


def rubin_kernel(kernel):
    return kernel.__module__.endswith("_rubin")


@pytest.mark.L0
@pytest.mark.parametrize("entry", ["wrapper", "api"])
@pytest.mark.parametrize("gpus_id", list(OPERAND_GPUS))
@pytest.mark.parametrize("kind", ["glu", "dglu", "quant"])
def test_block_scaled_glu_runs_on_the_operand_gpu(operand_gpu_not_current, kind, gpus_id, entry):
    """The kernel (Rubin twin or SM100), support checks, compile and default stream follow a_tensor's GPU, not the
    current one, and the caller's current device is restored: SM107 operands take the Rubin GLU with compact NVFP4 SFA
    rows (which the SM100 kernel rejects), the Rubin dGLU and the Rubin quant twin with N_CHUNK while an SM100 GPU is
    current, and the reverse.  "wrapper" calls the wrapper; "api" runs the wrapper's body without the wrapper's own
    device scope, so the public API classes (GroupedGemmGluSm100 / GroupedGemmDgluSm100 / GroupedGemmQuantSm100) and the
    block-scaled implementations carry the device themselves."""
    import inspect

    operand, current = OPERAND_GPUS[gpus_id]
    problem, compact = operand_gpu_case(kind, operand)
    wrapper, kwargs = operand_gpu_call(kind, problem, compact)
    run = wrapper if entry == "wrapper" else inspect.unwrap(wrapper)
    gpus = operand_gpu_not_current(operand, current)
    run(**kwargs)
    assert torch.cuda.current_device() == gpus.other
    assert [rubin_kernel(kernel) for kernel in gpus.kernels] == [operand == (10, 7)]
    assert gpus.events == gpus.expected_events()


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["glu", "dglu", "quant"])
def test_block_scaled_glu_on_the_current_gpu_is_detected(operand_gpu_not_current, monkeypatch, kind):
    """The check above detects a kernel chosen on the current GPU: with the operand-device scope turned off, SM107
    operands with an SM100 GPU current get the SM100 kernels, whose constructor rejects compact NVFP4 SFA rows."""
    from cudnn.gemm.cutedsl.grouped import backend_utils
    from contextlib import nullcontext

    problem, compact = operand_gpu_case(kind, (10, 7))
    wrapper, kwargs = operand_gpu_call(kind, problem, compact)
    monkeypatch.setattr(backend_utils, "device_context", lambda device: nullcontext())
    gpus = operand_gpu_not_current((10, 7), (10, 0), stop=True)
    if kind == "glu":
        with pytest.raises(ValueError, match="compact_sfa_sf_warp requires"):
            wrapper(**kwargs)
        assert gpus.kernels == []
    else:
        with pytest.raises(CompiledOnly):
            wrapper(**kwargs)
        assert [rubin_kernel(kernel) for kernel in gpus.kernels] == [False]


def skip_unless_gpu_1_compiles():
    """Skip unless GPU 1 is SM10x and CuTe DSL compiles for it with GPU 0 current: GPUs 0 and 1 have the same compute
    capability, or CUTE_DSL_ARCH names GPU 1's architecture.  CuTe DSL's default compile target and its occupancy query
    follow the process's default target, not the operands' GPU, so on a host with GPUs of different architectures the
    call fails with CUDA_ERROR_NO_BINARY_FOR_GPU unless CUTE_DSL_ARCH is set."""
    skip_unless_sm10x(1)
    major, minor = torch.cuda.get_device_capability(1)
    target = f"sm_{major}{minor}a"
    arch = os.environ.get("CUTE_DSL_ARCH")
    if arch is None and torch.cuda.get_device_capability(0) != (major, minor):
        pytest.skip(f"GPUs 0 and 1 have different architectures: set CUTE_DSL_ARCH={target} (GPU 1's) to run")
    if arch is not None and arch != target:
        pytest.skip(f"CUTE_DSL_ARCH={arch} is not GPU 1's architecture: set CUTE_DSL_ARCH={target} to run")


@pytest.mark.L1
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("kind", ["glu", "dglu"])
# The module's autouse check reads the current GPU (GPU 0); this test launches on GPU 1 and checks that GPU itself.
@pytest.mark.parametrize("require_sm10x", [pytest.param(None, id="gpu1")])
def test_block_scaled_glu_on_another_gpu(kind):
    """Operands on GPU 1 while GPU 0 is current give the bytes of the same call with GPU 1 current, on GPU 1, and GPU 0
    stays current.  Runs with two or more GPUs when GPU 1 is SM10x and either GPUs 0 and 1 have the same compute
    capability or CUTE_DSL_ARCH names GPU 1's architecture (e.g. CUTE_DSL_ARCH=sm_100a); otherwise it skips (see
    skip_unless_gpu_1_compiles)."""
    skip_unless_gpu_1_compiles()
    with torch.cuda.device(1):
        problem, compact = operand_gpu_case(kind, tuple(torch.cuda.get_device_capability()))
        wrapper, kwargs = operand_gpu_call(kind, problem, compact)
        expected = wrapper(**kwargs)
    names = ("c_tensor", "d_tensor") if kind == "glu" else ("d_row_tensor", "dprob_tensor")
    with torch.cuda.device(0):
        if kind == "dglu":
            kwargs["dprob_tensor"] = torch.zeros_like(kwargs["dprob_tensor"])
        actual = wrapper(**kwargs)
        assert torch.cuda.current_device() == 0
    torch.cuda.synchronize(1)
    rows = bs.valid_rows(problem)
    for name in names:
        assert actual[name].device == problem["a"].device, name
        assert torch.equal(bs.raw(actual[name][:rows]), bs.raw(expected[name][:rows])), name
