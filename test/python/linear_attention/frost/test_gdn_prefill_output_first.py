# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The output-first order of the chunked GDN prefill kernel: which plans take it, and that it writes the default order's bytes.

The order puts the operands of a chunk's output product first in the two compute groups (``gdn_prefill_f16.py``).  It is a
choice of speed that the plan makes from the call's configuration (``engine.output_first_refusal``): one bf16 sequence of
key width 128 that runs as one launch of the value-width split on compute capability 10.0, inside a range of token rows.
Every other plan builds the default order.  The selection tests need no GPU; the plan tests read the plan object the engine
builds for a graph node and launch nothing; the byte tests run the public op twice on the same operands, once as the plan
chooses and once with the selection refused, and compare output and state pool bit for bit, and against the fp64
recurrence.  The selection does not read the gate options of a call (q / k normalisation, the safe gate, the beta sigmoid
and its doubled form, the linear gate domain).  The safe gate, the beta sigmoid and the gate domain each change the build
of the kernel (the q / k normalisation is a kernel of its own): the byte tests run twelve sets of them, and the two forms
of the call the order's speed was measured on, at 1,024 and 8,192 tokens."""

import inspect

import pytest
import torch

from cudnn.linear_attention.frost import gdn_engine
from cudnn.linear_attention.frost.common.piece_chain import DV_SPLIT_TILES
from cudnn.linear_attention.frost.engine import OUTPUT_FIRST_ROWS, OutputFirstFacts, output_first_refusal
from linear_attention.test_la import (
    FWD_TOL,
    SEED,
    STATE_TOL,
    Backend,
    assert_bitwise,
    assert_rms_close,
    clear_caches,
    frost_la_unavailable,
    gate_domain_pair,
    gate_mode_case,
    make_case,
    random_state,
    reference,
    run_fwd,
    sm_count,
    state_pool,
)
from test_gdn_value_width_split import KEY_HEADS, SUB_TOKENS, VALUE_HEADS, WIDTH, build_plan

gdn_prefill_f16 = pytest.importorskip("cudnn.linear_attention.frost.kernel.gdn_prefill_f16")
gdn_warmup_forward_f16 = pytest.importorskip("cudnn.linear_attention.frost.kernel.gdn_warmup_forward_f16")

B_T = gdn_prefill_f16.CFG.B_T
FIRST_ROWS, LAST_ROWS = OUTPUT_FIRST_ROWS
MID_ROWS = (FIRST_ROWS + LAST_ROWS) // 2
SERVED = (10, 0)  # the compute capability the order is taken on
PLAN_SMS = 152  # an SM count at which one sequence of 48 value heads splits in one wave and chains past the last row

TAKEN = OutputFirstFacts(compute_capability=SERVED, num_seqs=1, rows=MID_ROWS, scheme="dv_split")

REFUSED = [
    pytest.param(dict(compute_capability=(10, 3)), "capability", id="capability_10_3"),
    pytest.param(dict(compute_capability=(10, 7)), "capability", id="capability_10_7"),
    pytest.param(dict(compute_capability=(12, 0)), "capability", id="capability_12_0"),
    pytest.param(dict(num_seqs=2), "sequences", id="two_sequences"),
    pytest.param(dict(num_seqs=16), "sequences", id="sixteen_sequences"),
    pytest.param(dict(scheme="uncut"), "scheme", id="uncut"),
    pytest.param(dict(scheme="warmup"), "scheme", id="split_table"),
    pytest.param(dict(scheme="chain"), "scheme", id="chain"),
    pytest.param(dict(expand_num=3), "expand_num", id="expanded_timeline"),
    pytest.param(dict(state_in_place=False), "state", id="state_not_in_place"),
    pytest.param(dict(checkpoints=True), "checkpoints", id="checkpoint_rows"),
    pytest.param(dict(tail=True), "tail", id="tail"),
    pytest.param(dict(context=True), "context", id="context"),
    pytest.param(dict(open_chunk=True), "open_chunk", id="open_chunk"),
    pytest.param(dict(io_name="float16"), "dtype", id="fp16_operands"),
    pytest.param(dict(dim_k=64), "key_width", id="key_width_64"),
    pytest.param(dict(rows=FIRST_ROWS - 1), "rows", id="below_the_first_row"),
    pytest.param(dict(rows=LAST_ROWS + 1), "rows", id="past_the_last_row"),
]


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("rows", [FIRST_ROWS, FIRST_ROWS + 1, MID_ROWS, LAST_ROWS - 1, LAST_ROWS])
def test_selection_takes_one_sequence_inside_the_row_range(rows):
    """Both ends of the row range, their inner neighbours and the middle."""
    assert output_first_refusal(TAKEN._replace(rows=rows)) is None


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("change, reason", REFUSED)
def test_selection_refuses(change, reason):
    """One fact changed at a time: each refusal names its reason."""
    assert output_first_refusal(TAKEN) is None
    assert output_first_refusal(TAKEN._replace(**change)) == reason


def build_cfg(**change):
    """The build config of the value-width split of one sequence on an fp32 state table, with ``change``."""
    import cutlass

    call = dict(max_active_clusters=PLAN_SMS, use_initial_state=True, d_k=WIDTH, d_v=WIDTH // DV_SPLIT_TILES, tiles_per_head=DV_SPLIT_TILES, output_first=True)
    call.update(change)
    return gdn_prefill_f16.build_cfg(cutlass.BFloat16, cutlass.Float32, **call)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_build_config_carries_the_order():
    assert build_cfg().output_first
    assert not build_cfg(output_first=False).output_first


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "change",
    [
        pytest.param(dict(expand_num=SUB_TOKENS), id="expanded_timeline"),
        pytest.param(dict(use_initial_state=False), id="no_initial_state"),
        pytest.param(dict(enable_checkpoints=True, checkpoint_dtype="BFloat16"), id="checkpoint_rows"),
        pytest.param(dict(tinv_source="gmem"), id="factor_from_memory"),
    ],
)
def test_build_config_refuses_the_order_outside_its_builds(change):
    """A build the order is not written for raises instead of building another order under its name."""
    if "checkpoint_dtype" in change:
        import cutlass

        change = dict(change, checkpoint_dtype=getattr(cutlass, change["checkpoint_dtype"]))
    build_cfg(**dict(change, output_first=False))
    with pytest.raises(ValueError, match="output_first"):
        build_cfg(**change)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_kernel_refuses_the_order_without_a_state_stage_per_chunk():
    """The kernel's own guard, which compute group 1 calls while the kernel is traced: ``build_cfg`` refuses the order
    without an initial state first, so only a config that carries the order past it reaches the guard.  Such a config is
    refused by name; the order with an initial state and the default order without one are not."""
    gdn_prefill_f16.require_state_stage_per_chunk(build_cfg())
    gdn_prefill_f16.require_state_stage_per_chunk(build_cfg(output_first=False, use_initial_state=False))
    carried_past = build_cfg(output_first=False, use_initial_state=False)
    carried_past.output_first = True
    with pytest.raises(ValueError, match="output_first.*use_initial_state=False"):
        gdn_prefill_f16.require_state_stage_per_chunk(carried_past)
    assert "require_state_stage_per_chunk(cfg)" in inspect.getsource(gdn_prefill_f16.compute1_warp_group)


PLANS = [
    pytest.param(dict(lengths=[FIRST_ROWS]), SERVED, "dv_split", None, id="first_row"),
    pytest.param(dict(lengths=[LAST_ROWS]), SERVED, "dv_split", None, id="last_row"),
    pytest.param(dict(lengths=[FIRST_ROWS - 1]), SERVED, "dv_split", "rows", id="below_the_first_row"),
    pytest.param(dict(lengths=[LAST_ROWS + 1]), SERVED, "dv_split", "rows", id="past_the_last_row"),
    pytest.param(dict(lengths=[2 * LAST_ROWS]), SERVED, "chain", "scheme", id="chain"),
    pytest.param(dict(lengths=[MID_ROWS]), (10, 3), "dv_split", "capability", id="capability_10_3"),
    pytest.param(dict(lengths=[MID_ROWS]), (10, 7), "dv_split", "capability", id="capability_10_7"),
    pytest.param(dict(lengths=[MID_ROWS // 2] * 2), SERVED, None, "sequences", id="two_sequences"),
    pytest.param(dict(lengths=[MID_ROWS], batch_invariant=True), SERVED, "uncut", "scheme", id="batch_invariant"),
    pytest.param(dict(lengths=[FIRST_ROWS], householders=SUB_TOKENS), SERVED, "dv_split", "expand_num", id="expanded_timeline"),
    pytest.param(dict(lengths=[FIRST_ROWS], cadence=B_T), SERVED, "dv_split", "checkpoints", id="checkpoint_rows"),
    pytest.param(dict(lengths=[MID_ROWS], half=True), SERVED, "dv_split", "dtype", id="fp16_operands"),
    pytest.param(dict(lengths=[MID_ROWS], key_dim=WIDTH // 2), SERVED, "dv_split", "key_width", id="key_width_64"),
]


def scheme_of(plan):
    """The scheme a plan chose, as the selection is told it."""
    return "chain" if plan.chain else "dv_split" if plan.dv_split else "warmup" if plan.split else "uncut"


@pytest.mark.L0
@pytest.mark.parametrize("call, capability, scheme, reason", PLANS)
def test_plan_asks_the_selection(monkeypatch, call, capability, scheme, reason):
    """The plan the engine builds for a node carries the selection's answer for its own configuration: one in-place
    sequence of 16 key / 48 value heads planned for ``PLAN_SMS`` SMs, at both ends of the row range, on either side of it,
    where it chains, on the other compute capabilities, and in the forms the order is not taken for.  ``scheme`` is the
    scheme the cell stands for (``None``: whatever the plan chose); a plan of another scheme is another cell."""
    skip = frost_la_unavailable()
    if skip:
        pytest.skip(skip)
    monkeypatch.setattr(gdn_engine, "multiprocessor_count", lambda device: PLAN_SMS)
    monkeypatch.setattr(gdn_engine, "compute_capability", lambda device: capability)
    plan = build_plan(**call)
    assert scheme is None or scheme_of(plan) == scheme
    assert plan.output_first_refusal == reason
    assert plan.output_first == (reason is None)


@pytest.fixture
def frost(monkeypatch):
    """A FROST engine on a GPU where the split of the 48 value heads fits in one wave; the build configs of the prefill
    kernel the test's plans compile."""
    skip = frost_la_unavailable()
    if skip:
        pytest.skip(skip)
    if DV_SPLIT_TILES * VALUE_HEADS > sm_count():
        pytest.skip(f"two thread blocks per head ({DV_SPLIT_TILES * VALUE_HEADS}) do not fit in one wave of {sm_count()} SMs")
    built = []
    real_build_cfg = gdn_prefill_f16.build_cfg

    def recording_build_cfg(*args, **kwargs):
        cfg = real_build_cfg(*args, **kwargs)
        built.append(cfg)
        return cfg

    monkeypatch.setattr(gdn_prefill_f16, "build_cfg", recording_build_cfg)
    monkeypatch.setattr(gdn_warmup_forward_f16, "warmup_forward_cache", {})
    clear_caches()
    yield Backend("frost"), built
    clear_caches()


def pooled_forward(backend, case, packed, **options):
    """The op on a fresh state pool that holds ``packed`` and receives the final state: ``(o, pool, indices)``."""
    pool, indices, _ = state_pool(case, packed)
    o, final_state = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True, **options)
    assert final_state is pool
    torch.cuda.synchronize()
    return o, pool, indices


def table_forward(backend, case, packed, **options):
    """The op on a fresh state table that holds ``packed`` and is overwritten by the final state: ``(o, table, its rows)``."""
    table = packed.clone()
    o, final_state = run_fwd(backend, case, initial_state=table, output_final_state=True, overwrite_initial_state=True, **options)
    assert final_state is table
    torch.cuda.synchronize()
    return o, table, torch.arange(case.N, device=table.device)


def one_sequence(tokens):
    """One sequence of 16 key / 48 value heads of width 128."""
    return make_case("gdn", torch.bfloat16, seq_lens=[tokens], H=KEY_HEADS, HV=VALUE_HEADS, K=WIDTH, V=WIDTH, lo=0.9)


def assert_writes_the_default_orders_bytes(monkeypatch, frost, case, options=None, flags=None, twin=None, oracle=None, forward=pooled_forward):
    """``case`` through the op with ``options`` twice on a state pool (or as ``forward`` holds the state), as the plan
    chooses and with the selection refused.  Where the plan takes the order (compute capability ``SERVED`` only) the
    output-first build carries the config fields ``flags``, and output and pool are bit for bit those of the refused plan
    and agree with the fp64 recurrence of ``twin`` (``case`` itself by default) under ``oracle``; on every other compute
    capability the plan builds the default order."""
    backend, built = frost
    options, flags, oracle = options or {}, flags or {}, oracle or {}
    packed = random_state(case)
    taken = tuple(gdn_engine.compute_capability(torch.cuda.current_device())) == SERVED
    o_on, pool_on, indices = forward(backend, case, packed, **options)
    assert built and any(cfg.output_first for cfg in built) == taken
    if not taken:
        return
    ordered = [cfg for cfg in built if cfg.output_first]
    assert all(cfg.tiles_per_head == DV_SPLIT_TILES for cfg in ordered)
    assert all(getattr(cfg, name) == value for cfg in ordered for name, value in flags.items())
    built.clear()
    monkeypatch.setattr(gdn_engine, "output_first_refusal", lambda facts: "refused by the test")
    clear_caches()
    o_off, pool_off, _ = forward(backend, case, packed, **options)
    assert built and not any(cfg.output_first for cfg in built)
    assert_bitwise("o[output-first order]", o_on, o_off)
    assert_bitwise("pool[output-first order]", pool_on, pool_off)
    o_ref, fs_ref = reference(case if twin is None else twin, initial_state=packed, **oracle)
    assert_rms_close("o", o_on, o_ref, FWD_TOL[case.dtype])
    assert_rms_close("final_state", pool_on[indices.long()], fs_ref, STATE_TOL[case.dtype])


@pytest.mark.L0
@pytest.mark.parametrize(
    "tokens",
    [
        pytest.param(FIRST_ROWS, id="whole_chunks"),
        pytest.param(FIRST_ROWS + 1, id="odd_chunk_count_and_a_partial_chunk"),
        pytest.param(FIRST_ROWS + 3 * B_T - 1, id="several_pairs_and_a_partial_chunk"),
    ],
)
def test_output_first_order_writes_the_default_orders_bytes(monkeypatch, frost, tokens):
    """One sequence of 16 key / 48 value heads on a state pool, at the first row of the range (an even number of whole
    chunks), one token past it (an odd number of chunks, the last one partial) and over several pairs.  Where the plan
    takes the order, output and pool are bit for bit those of the same plan with the selection refused, and agree with the
    fp64 recurrence; on every other compute capability the plan builds the default order."""
    assert_writes_the_default_orders_bytes(monkeypatch, frost, one_sequence(tokens))


GATE_OPTIONS = [
    pytest.param(("l2norm",), id="l2norm"),
    pytest.param(("safe_gate",), id="safe_gate"),
    pytest.param(("beta_sigmoid",), id="beta_sigmoid"),
    pytest.param(("l2norm", "safe_gate"), id="l2norm_safe_gate"),
    pytest.param(("l2norm", "beta_sigmoid"), id="l2norm_beta_sigmoid"),
    pytest.param(("safe_gate", "beta_sigmoid"), id="safe_gate_beta_sigmoid"),
    pytest.param(("l2norm", "safe_gate", "beta_sigmoid"), id="l2norm_safe_gate_beta_sigmoid"),
    pytest.param(("beta_sigmoid", "neg_eigval"), id="beta_sigmoid_neg_eigval"),
    pytest.param(("l2norm", "safe_gate", "beta_sigmoid", "neg_eigval"), id="l2norm_safe_gate_beta_sigmoid_neg_eigval"),
    pytest.param(("linear_gate",), id="linear_gate"),
    pytest.param(("linear_gate", "beta_sigmoid"), id="linear_gate_beta_sigmoid"),
    pytest.param(("linear_gate", "beta_sigmoid", "neg_eigval"), id="linear_gate_beta_sigmoid_neg_eigval"),
]


def with_gate_options(case, chosen):
    """``case`` under the gate options ``chosen``: ``(the op's case, its kwargs, the build config fields of the prefill
    kernel, the fp64 recurrence's case, its kwargs)``.  ``safe_gate`` hands raw gate logits with drawn ``a_log`` and
    ``dt_bias``; ``beta_sigmoid`` hands beta logits; ``neg_eigval`` doubles that sigmoid, which the recurrence takes as the
    activated beta; ``linear_gate`` hands the decay itself, which the recurrence takes as its logarithm."""
    options, oracle = {}, {}
    if "l2norm" in chosen:
        options["use_qk_l2norm_in_kernel"], oracle["l2norm"] = True, True
    if "safe_gate" in chosen:
        case, safe_options, safe_oracle = gate_mode_case(case, "safe", params="random")
        options.update(safe_options)
        oracle.update(safe_oracle)
    twin = case
    if "linear_gate" in chosen:
        twin, case = gate_domain_pair(case, torch.float32)
        options["gate_domain"] = "linear"
    if "beta_sigmoid" in chosen:
        case, sigmoid_options, sigmoid_oracle = gate_mode_case(case, "sigmoid_beta", seed=SEED + 11)
        options.update(sigmoid_options)
        logits = case.gates["beta"]
        if "neg_eigval" in chosen:
            options["allow_neg_eigval"] = True
            twin = twin.clone(gates=dict(twin.gates, beta=2.0 * logits.float().sigmoid()))
        else:
            oracle.update(sigmoid_oracle)
            twin = twin.clone(gates=dict(twin.gates, beta=logits))
    flags = dict(
        log_gate="linear_gate" not in chosen,
        safe_gate="safe_gate" in chosen,
        beta_sigmoid="beta_sigmoid" in chosen,
        allow_neg_eigval="neg_eigval" in chosen,
    )
    return case, options, flags, twin, oracle


@pytest.mark.L0
@pytest.mark.parametrize(
    "tokens",
    [
        pytest.param(FIRST_ROWS, id="whole_chunks"),
        pytest.param(FIRST_ROWS + 1, id="odd_chunk_count_and_a_partial_chunk"),
    ],
)
@pytest.mark.parametrize("chosen", GATE_OPTIONS)
def test_output_first_order_writes_the_default_orders_bytes_under_gate_options(monkeypatch, frost, chosen, tokens):
    """The sequence of the test above under twelve sets of gate options the order is taken with: q / k normalisation, the
    safe gate and the beta sigmoid one, two and three at a time, the doubled beta sigmoid, and the linear gate domain
    alone, with the beta sigmoid and with its doubled form.  At the first row of the range and one token past it, the
    output-first build carries the options, and output and pool are bit for bit those of the refused plan and agree with
    the fp64 recurrence."""
    case, options, flags, twin, oracle = with_gate_options(one_sequence(tokens), chosen)
    assert_writes_the_default_orders_bytes(monkeypatch, frost, case, options, flags, twin, oracle)


def measured_form(form, tokens):
    """One sequence in a form of the call the order's speed was measured on: ``(the op's case, its kwargs, the build config
    fields of the prefill kernel, the fp64 recurrence's case, its kwargs, how the state is held)``.  ``logits`` hands bf16
    gate logits and bf16 beta logits to the safe gate and the beta sigmoid, with q / k normalisation in the kernel, on a
    state pool; ``activated`` hands the fp32 decay itself and an fp32 activated beta on one state table that the final state
    overwrites."""
    case = one_sequence(tokens)
    if form == "activated":
        twin, case = gate_domain_pair(case, torch.float32)
        flags = dict(log_gate=False, safe_gate=False, beta_sigmoid=False, allow_neg_eigval=False)
        return case, dict(gate_domain="linear"), flags, twin, {}, table_forward
    assert form == "logits", form
    case, options, oracle = gate_mode_case(case, "safe", params="random")
    case = case.clone(gates=dict(case.gates, g=case.gates["g"].to(torch.bfloat16)))
    options["dt_bias"] = oracle["dt_bias"] = options["dt_bias"].to(torch.bfloat16)
    case, sigmoid_options, sigmoid_oracle = gate_mode_case(case, "sigmoid_beta", seed=SEED + 11)
    options.update(sigmoid_options, use_qk_l2norm_in_kernel=True)
    oracle.update(sigmoid_oracle, l2norm=True)
    flags = dict(log_gate=True, safe_gate=True, beta_sigmoid=True, allow_neg_eigval=False)
    return case, options, flags, case, oracle, pooled_forward


@pytest.mark.L0
@pytest.mark.parametrize("tokens", [pytest.param(1024, id="1024_tokens"), pytest.param(8192, id="8192_tokens")])
@pytest.mark.parametrize(
    "form",
    [
        pytest.param("logits", id="bf16_gate_and_beta_logits_on_a_pool"),
        pytest.param("activated", id="fp32_decay_and_beta_on_a_table"),
    ],
)
def test_output_first_order_writes_the_default_orders_bytes_in_the_measured_forms(monkeypatch, frost, form, tokens):
    """The two forms of the one-sequence call the order's speed was measured on, at 1,024 and 8,192 tokens: bf16 gate and
    beta logits through the kernel's safe gate and beta sigmoid on a state pool, and an fp32 decay with an fp32 activated
    beta on a state table overwritten in place.  The output-first build carries the form's options, and output and final
    state are bit for bit those of the refused plan and agree with the fp64 recurrence."""
    assert FIRST_ROWS <= tokens <= LAST_ROWS
    case, options, flags, twin, oracle, forward = measured_form(form, tokens)
    assert case.gates["g"].dtype == case.gates["beta"].dtype == (torch.bfloat16 if form == "logits" else torch.float32)
    assert_writes_the_default_orders_bytes(monkeypatch, frost, case, options, flags, twin, oracle, forward)
