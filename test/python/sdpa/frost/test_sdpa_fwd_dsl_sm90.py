# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for the FROST SM90 DSL SDPA-forward engine against a torch reference.

SM90 serves native D64/D128/D256/D512 f16/bf16 prefill; this file retains the D512
forward suite. At exact (128, 128) a 128 x 128 tile names the dedicated D128 template (#378),
whose numerics and graph route are test_sdpa_fwd_d128_sm90.py's. The end-to-end half runs
through test_sdpa_fwd_dsl_sm100.py: its runners, fp32 references and tolerances are
arch-neutral apart from a module-level ``_ARCH`` fed to
``half_engine_names(arch)``, so the ``sm100`` fixture selects the Hopper owners and SM90 runs the same
graphs and assertions at its own head dim (test/AGENTS.md). The rest is what only SM90 has: the
row's envelope floors, the options its adapter declines, the adapter's flavor pick, and its own
templates, THD arm and wrapper.
"""

import contextlib
import math

import pytest
import torch

from test_utils import torch_fork_set_rng

import cudnn
from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL
from frost_test_utils import _SM, _is_plan_for, requires_dsl, half_engine_names

import test_sdpa_fwd_dsl_sm100 as _sm100  # module scope: the mask table below is read at collection
from test_sdpa_fwd_dsl_sm100 import _bhsd
from test_sdpa_fwd_dsl_sm107 import _caps, _f16_facts, _gate_facts
from test_sdpa_fwd_heuristics import _facts as _heuristic_facts

# Own device gate: test_sdpa_fwd_dsl_sm100.py's ``requires_blackwell`` is a pytestmark, so it
# does not reach its runners called as functions, and widening it would put three other arch
# lines at risk. Same shape as test_sdpa_fwd_dsl_sm120.py's.
pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(_SM != 90, reason="needs an SM90 Hopper GPU, have " + ("none" if _SM is None else f"sm_{_SM}")),
    requires_dsl,
]

_D = 512
_SCALE = 1.0 / math.sqrt(_D)
_ROW = "sdpa_fwd_sm90_f16_three_wg"
_SHAPE = (1, 2, 64, _D)


@pytest.fixture
def sm100(monkeypatch):
    """The SM100 suite's runners, pinned to the SM90 row. The pin is strict: no other engine
    can satisfy these tests (delete the row and every ``select_engine`` here fails)."""
    monkeypatch.setattr(_sm100, "_ARCH", "sm90")
    return _sm100


def _api(s_kv=_SHAPE[2], dtype=torch.float16, d=_D, **kw):
    """A dense SM90 adapter at head dim ``d``; the decline tests below stop at check_support."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    b, h, s_q, _ = _SHAPE
    q, k, v, o = (_bhsd(b, h, s, d, dtype) for s in (s_q, s_kv, s_kv, s_q))
    return SdpaFwdDslSm90(q, k, v, o, **kw)


def _offered_ids():
    from cudnn.engines import manifest

    family = next(f for f in manifest.MANIFEST if f.name == "frost_sdpa_fwd")
    return {name: family.offered_ids()[name] for name in half_engine_names("sm90")}


def _facts(gated=False, **kw):
    """(512, 512) f16 facts for a Hopper graph, with or without the gate tail."""
    make = _gate_facts if gated else _f16_facts
    return make(**{"d_qk": _D, "d_v": _D, "device_cc": (9, 0), **kw})


# --- Graph API, mask families and the schedules -------


@torch_fork_set_rng(seed=0)
def test_dsl_sm90_graph_api(sm100):
    """The canonical smoke case, repinned: a graph with no length tensor (both seq-lens slots
    bind null pointers) and no Stats, so the LSE store compiles out and the workspace is 0."""
    sm100.test_sdpa_fwd_dsl_sm100_graph_api(torch.float16, True, _D)


# One case per mask family. dtype / GQA / sink rotate with the index, so each value runs under
# several masks without the 128-case cartesian (a one-off probe; its result is in the tracker).
_MASK_CASES = [pytest.param(layout, mask, i, id=f"{layout}-{mask}") for layout in ("dense", "thd") for i, mask in enumerate(_sm100._COMBO_MASKS[layout])]


@pytest.mark.parametrize("layout,mask,i", _MASK_CASES)
@torch_fork_set_rng(seed=0)
def test_dsl_sm90_mask_families(sm100, layout, mask, i):
    """Each family is its own ``config_sm90.TemplateParams`` specialization."""
    dtype = (torch.float16, torch.bfloat16)[i % 2]
    h_q, h_kv = ((8, 8), (8, 2))[i // 2 % 2]
    sink = torch.randn(1, h_q, 1, 1, dtype=torch.float32, device="cuda") if i // 4 % 2 else None
    (sm100._combo_dense if layout == "dense" else sm100._combo_thd)(_D, dtype, h_q, h_kv, _SCALE, sink, mask)


@torch_fork_set_rng(seed=0)
def test_dsl_sm90_dense_unmasked_partial_kv_tile(sm100):
    """No mask and no device lengths: the last KV tile's padding mask folds at compile time, and
    the fold's operand must stay a runtime value -- a folded float literal cannot be encoded into
    the inline PTX and raises a constraint 'n' ICE. The mask families all land on a whole tile."""
    b, h_q, h_kv, s_q, s_kv, dtype = 2, 4, 2, 70, 100, torch.float16
    q, k, v = (sm100._bhsd(b, h, s, _D, dtype) for h, s in ((h_q, s_q), (h_kv, s_kv), (h_kv, s_kv)))
    o = sm100._run_dsl_graph(q, k, v, scale=_SCALE, dtype=dtype, sdpa_kwargs={})
    torch.testing.assert_close(o, sm100._ref_sdpa_full(q, k, v, scale=_SCALE), atol=5e-2, rtol=3e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("singleton_stride", [0, 1, 2**31 + 1], ids=["zero", "odd", "int64"])
@pytest.mark.parametrize("b,h,s_q,s_kv", [(1, 1, 1, 65), (2, 1, 3, 65), (2, 2, 3, 1)], ids=["batch-head-query", "head", "kv-sequence"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm90_graph_singleton_strides(sm100, monkeypatch, dtype, singleton_stride, b, h, s_q, s_kv):
    """Bind the compiled strides even when the IR declares different size-1 strides."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90
    from frost_test_utils import select_engine

    q, k, v = (_bhsd(b, h, s, _D, dtype) for s in (s_q, s_kv, s_kv))
    # A gapped output with a nonzero aligned offset; padding must stay untouched.
    o_storage = torch.full((b * s_q * h * (_D + 8) + 16,), float("nan"), dtype=dtype, device="cuda")
    o = o_storage[8:-8].view(b, s_q, h, _D + 8)[..., :_D].transpose(1, 2)
    compile_api = SdpaFwdDslSm90.compile
    launches = []

    def compile_checked(api):
        compile_api(api)
        spec = api._dense_spec
        launch = spec.fn
        # Retain immutable frame metadata, not api/spec: the native binder owns
        # this recorder, so capturing its owning spec creates an uncollectable cycle.
        index, strides = spec.index, api._strides

        def checked_launch(*args):
            # Check the positional pointer frame, including singleton canonicalization.
            for name, original, expected in zip(("q", "k", "v", "o"), (q, k, v, o), strides):
                assert args[index[name + "_ptr"]] == original.data_ptr()
                assert args[index[name + "_strides"]] == (expected[0], expected[2], expected[1])
            launches.append(True)
            return launch(*args)

        spec.fn = checked_launch
        # The native binder retains its entry at plan construction. Rebuild it
        # so this recorder still inspects the entry the graph actually calls.
        if spec.native is not None:
            spec.native = type(spec.native)(spec)

    monkeypatch.setattr(SdpaFwdDslSm90, "compile", compile_checked)
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    graph = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)

    def ir_strides(tensor):
        return tuple(singleton_stride if size == 1 else stride for size, stride in zip(tensor.shape, tensor.stride()))

    q_ir, k_ir, v_ir = (graph.tensor_like(t).set_stride(ir_strides(t)) for t in (q, k, v))
    o_ir, _ = graph.sdpa(q=q_ir, k=k_ir, v=v_ir, generate_stats=False, attn_scale=_SCALE)
    o_ir.set_output(True).set_dim(o.shape).set_stride(ir_strides(o))
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])
    select_engine(graph, _ROW, pack_gqa=False)
    graph.check_support()
    graph.build_plans()
    workspace = torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device="cuda")
    graph.execute({q_ir: q, k_ir: k, v_ir: v, o_ir: o}, workspace)
    assert len(launches) == 1
    torch.testing.assert_close(o, sm100._ref_sdpa_full(q, k, v, scale=_SCALE), atol=5e-2, rtol=3e-2)
    assert torch.isnan(o_storage[:8]).all() and torch.isnan(o_storage[-8:]).all()
    assert torch.isnan(o_storage[8:-8].view(b, s_q, h, _D + 8)[..., _D:]).all()


@pytest.mark.parametrize("port", range(4), ids=["q", "k", "v", "o"])
@pytest.mark.parametrize("mismatch", ["stride", "shape"])
def test_sm90_dense_rebinding_rejects_live_layout_changes(port, mismatch):
    """Singleton re-viewing must not conceal a different shape or a stride on a live axis."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    tensors = [torch.empty(2, 2, 3, _D, dtype=torch.float16, device="cuda") for _ in range(4)]
    api = SdpaFwdDslSm90(*tensors)
    api.compile()
    if mismatch == "stride":
        tensors[port] = torch.empty(2, 2, 3, _D + 8, dtype=torch.float16, device="cuda")[..., :_D]
    else:
        tensors[port] = tensors[port][:, :1].as_strided((2, 1, 3, _D), (6 * _D, 1, _D, 1))
    with pytest.raises(ValueError, match=f"{mismatch} mismatch"):
        api.execute(*tensors)


@pytest.mark.parametrize("scale", [-0.25, 0.0], ids=["negative", "zero"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm90_scale_sign(sm100, scale):
    """The scale's sign is compiled in: negative flips the row anchor to a minimum, zero drops the scores."""
    q, k, v = (sm100._bhsd(2, 4, 100, _D, torch.float16) for _ in range(3))
    o, lse = sm100._run_dsl_graph(q, k, v, scale=scale, dtype=torch.float16, sdpa_kwargs=dict(use_causal_mask=True), return_stats=True)
    o_ref, lse_ref = sm100._ref_sdpa_full(q, k, v, scale=scale, is_causal=True, return_stats=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse.squeeze(-1), lse_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("case", "args"),
    [
        # A short seq_len_q trims declared rows to O = 0 / LSE = -inf, sink or not; a keyless row with no sink is -inf too.
        pytest.param("test_dsl_sm100_bottom_right_keyless_rows", (_D, _D, False), id="q-trim-keyless-nosink"),
        pytest.param("test_dsl_sm100_bottom_right_keyless_rows", (_D, _D, True), id="q-trim-keyless-sink"),
        # Head-major (plain contiguous BHSD) storage: the kernel sorts each port's strides into its TMA order.
        pytest.param("test_dsl_sm100_singleton_seq_bhsd_storage", ("kv", _D), id="bhsd-contiguous-storage"),
        # The setup launch clamps the K/V tensor maps to the packed total; a zero-filled capacity tail cannot show it.
        pytest.param("test_dsl_sm100_thd_nan_capacity_tail", (torch.bfloat16, _D, _D), id="thd-nan-capacity-tail"),
        # Dense multi-row Stats in permuted, gapped storage: the store reads all three declared strides.
        pytest.param("_check_dsl_sm100_strided_stats", (_D, _D), id="strided-stats"),
    ],
)
@torch_fork_set_rng(seed=0)
def test_dsl_sm90_runs_the_sm100_case(sm100, case, args):
    """Whole SM100 cases whose own tables carry a D512 row, each reaching SM90 code no other case does."""
    getattr(sm100, case)(*args)


@torch_fork_set_rng(seed=0)
def test_dsl_sm90_plain_lpt_equals_the_default_schedule(sm100, monkeypatch):
    """A small causal graph always leads with LPT_L2 (plain LPT takes over above 50 MiB of K+V per
    KV head), so nothing else compiles the plain-LPT kernel. Schedulers are performance-only."""

    def select_lpt(graph, name, **_):
        index = next(i for i, p in enumerate(graph.plans) if _is_plan_for(graph.get_plan_name_at_index(i), name) and p.knobs.sched_policy == SCHED_LPT)
        graph.select_plan(index)
        return graph.plans[index]

    # S_q != S_kv keeps the diagonal top-left, the one dense mask arm the families above spell bottom-right.
    q, k, v = (sm100._bhsd(2, 4, s, _D, torch.float16) for s in (200, 300, 300))
    run = lambda: sm100._run_dsl_graph(q, k, v, scale=_SCALE, dtype=torch.float16, sdpa_kwargs=dict(use_causal_mask=True))  # noqa: E731
    o_default = run()
    torch.testing.assert_close(o_default, sm100._ref_sdpa_full(q, k, v, scale=_SCALE, is_causal=True), atol=5e-2, rtol=3e-2)
    monkeypatch.setattr(sm100, "_select_engine", select_lpt)
    assert torch.equal(run(), o_default)


# --- Attention sink at S_q == 1 (decode) -------
#
# #1095 lifted the python validator's ``sink_token`` x ``s_q == 1`` rule (pinned by
# test_sdpa_python_validate.py) and proved the SM100 row with the accept tests reused below.


@pytest.mark.parametrize("pack_gqa", [False, True], ids=["unpacked", "packed"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm90_decode_sink(sm100, pack_gqa):
    """Dense, bottom-right causal, padded KV with a zero-length batch: a keyless row is O = 0 / LSE = sink."""
    sm100.test_dsl_sm100_decode_sink(_D, 1, pack_gqa)


@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm90_decode_sink_thd(sm100, stats_layout):
    """A THD envelope of one: a sequence with no query, one with no keys, in either packed Stats layout (Rule S1)."""
    sm100._run_thd_stats_case(
        seq_lens_q=[1, 0, 1, 1], seq_lens_kv=[63, 64, 0, 129], d=_D, H_q=4, H_kv=1, mask="causal_br", with_sink=True, stats_layout=stats_layout
    )


@torch_fork_set_rng(seed=0)
def test_dsl_sm90_decode_sink_stats_log2(sm100):
    """Base-2 Stats convert at the one store site, so the keyless row's LSE is the sink logit in base 2 as well."""
    b, h_q, h_kv, s_kv, dtype = 3, 8, 2, 129, torch.bfloat16
    q, k, v = sm100._bhsd(b, h_q, 1, _D, dtype), sm100._bhsd(b, h_kv, s_kv, _D, dtype), sm100._bhsd(b, h_kv, s_kv, _D, dtype)
    seq_kv_lens = torch.tensor([s_kv, 0, 65], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    sink = torch.randn(1, h_q, 1, 1, dtype=torch.float32, device="cuda")
    sdpa_kwargs = dict(use_causal_mask_bottom_right=True, stats_use_log2=True)
    o, lse = sm100._run_dsl_graph(q, k, v, scale=_SCALE, dtype=dtype, sdpa_kwargs=sdpa_kwargs, seq_len_kv=seq_kv_lens, sink=sink, return_stats=True)
    o_ref, lse_ref = sm100._ref_sdpa_full(
        q, k, v, scale=_SCALE, is_causal=True, bottom_right=True, seq_kv_lens=seq_kv_lens, sinks=sink.flatten(), return_stats=True
    )
    log2_e = math.log2(math.e)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse.squeeze(-1), lse_ref * log2_e, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse.squeeze(-1)[1], sink.view(h_q, 1) * log2_e, atol=1e-4, rtol=0)


# --- Gemma4 full attention: GQA 32/4 at head_dim 512 -------


@pytest.mark.parametrize("scale", [_SCALE, 1.0], ids=["rsqrt_d", "unit_scale"])
@pytest.mark.parametrize("pack_gqa", [False, True], ids=["unpacked", "packed"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm90_gemma4_full_attention(sm100, pack_gqa, scale):
    """Gemma4's full-attention layers are the D512 GQA workload #991 names next to DeepSeek-V4's MQA.
    Causal over a ragged last tile, O and Stats checked, V a separate tensor from K
    (``attention_k_eq_v`` shares the projection, not the storage). ``unit_scale`` is Gemma4's own:
    Q and K arrive RMS-normed, which puts the logits near +-sqrt(D) -- the sharp-softmax regime the
    exact row anchor exists for."""
    h_q, h_kv, s, dtype = 32, 4, 200, torch.bfloat16
    q, k, v = (sm100._bhsd(1, h, s, _D, dtype) for h in (h_q, h_kv, h_kv))
    assert k.data_ptr() != v.data_ptr()
    o, lse = sm100._run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(use_causal_mask=True), pack_gqa=pack_gqa, return_stats=True)
    o_ref, lse_ref = sm100._ref_sdpa_full(q, k, v, scale=scale, is_causal=True, return_stats=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse.squeeze(-1), lse_ref, atol=2e-2, rtol=2e-2)


# --- THD launch ABI and the carved workspace -------
#
# SM90 launches on the SM120 ABI: both seq-lens slots always bind, and THD binds its metadata and
# tensor maps as ``seq_kv_lens``, with the S_q envelope and the length form as launch arguments.


@torch_fork_set_rng(seed=0)
def test_dsl_sm90_thd_cu_ragged(sm100):
    """Multi-tile ragged prefix sums; the decode cases above run the one-tile length form."""
    sm100._run_thd_stats_case(seq_lens_q=[130, 0, 64, 7], seq_lens_kv=[130, 5, 200, 7], d=_D, H_q=4, H_kv=2, mask="causal_br", cu_lens=True)


def test_sm90_thd_compile_key_is_plan_time_only():
    """Rule 4: neither the declared envelope nor the length form keys the THD artifact."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    def compiled(s, **kw):
        q, k, v, o = (_bhsd(2, 4, s, _D, torch.float16) for _ in range(4))
        api = SdpaFwdDslSm90(q, k, v, o, thd=True, **kw)
        assert api.check_support()
        api.compile()
        return api._compiled_kernel

    assert compiled(64) is compiled(200, cu_seq_q_lens=True, cu_seq_kv_lens=True)


def test_sm90_thd_workspace_is_carved_without_per_execute_allocation(monkeypatch):
    """Python Rule 1 on SM90's prepared launch: the frontend suite's
    THD case, repinned -- a real workspace size, loud undersized / absent refusals, zero warm allocations."""
    import test_sdpa_frontend_integration as frontend

    monkeypatch.setattr(frontend, "_FROST", _ROW)
    frontend.test_workspace_carve_no_per_execute_allocs_and_guards()


# --- The execute contract, on SM90's own launch arm -------


def test_sm90_execute_rejects_operands_that_contradict_the_compiled_plan():
    """The standalone entry checks the presence contract before binding a prepared frame,
    and every mismatch here is otherwise silent: a substituted zero sink still contributes exp(0)
    mass to the denominator, an unbound Stats output is simply never written, and the scale's SIGN
    is compiled in (the row anchor is a maximum or a minimum), so a flipped one is a wrong answer."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    b, h, s, d = _SHAPE
    q, k, v, o = (_bhsd(b, h, s, d, torch.float16) for _ in range(4))
    lse = torch.empty(b, h, s, dtype=torch.float32, device="cuda")
    sink = torch.randn(1, h, 1, 1, dtype=torch.float32, device="cuda")
    run = lambda api, **kw: api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, **kw)  # noqa: E731

    full = SdpaFwdDslSm90(q, k, v, o, sample_lse=lse, has_sink=True)
    assert full.check_support()
    with pytest.raises(RuntimeError, match="requires a compiled plan"):
        run(full, lse_tensor=lse, sinks=sink)
    full.compile()
    for kw, why in ((dict(lse_tensor=lse), "sinks is required"), (dict(sinks=sink), "lse_tensor is required")):
        with pytest.raises(ValueError, match=why):
            run(full, **kw)
    with pytest.raises(ValueError, match="does not match its compile-time sign mode"):
        run(full, lse_tensor=lse, sinks=sink, scale_softmax=-1.0)

    plain = SdpaFwdDslSm90(q, k, v, o)
    assert plain.check_support()
    plain.compile()
    lens = torch.full((b,), s, dtype=torch.int32, device="cuda")
    for kw, why in (
        (dict(sinks=sink), "without sink support"),
        (dict(lse_tensor=lse), "without an LSE output"),
        (dict(seq_kv_lens=lens), "without per-batch KV lengths"),
    ):
        with pytest.raises(ValueError, match=why):
            run(plain, **kw)


def test_sm90_thd_execute_does_not_sync():
    """Rule 3 on the arm that carries device lengths: after the warm run, execute reads nothing back
    to the host -- the lengths become the THD metadata on device, and the grid and the S_q envelope
    are plan-time. The ``.item()`` probe first proves the mode is armed, so this is RED against a
    deliberate read."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    b, h, s, d = _SHAPE
    q, k, v, o = (_bhsd(b, h, s, d, torch.float16) for _ in range(4))
    api = SdpaFwdDslSm90(q, k, v, o, thd=True)
    assert api.check_support()
    api.compile()
    lens = torch.full((b,), s, dtype=torch.int32, device="cuda")
    workspace = torch.empty(api.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda")
    run = lambda: api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens, workspace=workspace)  # noqa: E731
    run()  # warm: the first launch may legitimately sync
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with pytest.raises(RuntimeError):
            torch.zeros(1, device="cuda").item()
        run()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()


# --- Routing and the public wrapper -------


@torch_fork_set_rng(seed=0)
def test_sm90_graph_loads_its_own_template(sm100, monkeypatch):
    """The D512 graph's routing proof (D128's is test_sdpa_fwd_d128_sm90.py's): SM120 ships a prefill_d512_f16.py
    too, so the directory is the evidence."""
    from cudnn.sdpa.fwd import api_dsl

    loaded, load = [], api_dsl._load_kernel_template
    monkeypatch.setattr(api_dsl, "_load_kernel_template", lambda filename, *a, **kw: loaded.append(filename) or load(filename, *a, **kw))
    q, k, v = (sm100._bhsd(1, 2, 96, _D, torch.float16) for _ in range(3))
    sm100._run_dsl_graph(q, k, v, scale=_SCALE, dtype=torch.float16, sdpa_kwargs={})
    assert loaded == ["sm90/f16_three_wg/kernel.py"], loaded


@torch_fork_set_rng(seed=0)
def test_dsl_sm90_wrapper_matches_the_reference(sm100):
    """``sdpa_fwd_wrapper_dsl_sm90`` is public (api_index) and has no other caller under test/."""
    from cudnn.sdpa.fwd import sdpa_fwd_wrapper_dsl_sm90

    q, k, v = (sm100._bhsd(2, h, 100, _D, torch.float16) for h in (4, 2, 2))
    sinks = torch.randn(1, 4, 1, 1, dtype=torch.float32, device="cuda")
    o, lse = sdpa_fwd_wrapper_dsl_sm90(q, k, v, is_causal=True, sinks=sinks)
    o_ref, lse_ref = sm100._ref_sdpa_full(q, k, v, scale=_SCALE, is_causal=True, sinks=sinks.flatten(), return_stats=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse.squeeze(-1), lse_ref, atol=2e-2, rtol=2e-2)


@torch_fork_set_rng(seed=0)
def test_dsl_sm90_wrapper_serves_a_d128_claim_counter_plan(sm100, monkeypatch):
    """Without sinks the wrapper reaches the D128 kernel; a causal persistent plan past the claim gate needs the
    counter's workspace, which the wrapper must allocate (the gate is lowered so a small shape crosses it)."""
    from cudnn.sdpa.fwd import api_dsl, sdpa_fwd_wrapper_dsl_sm90

    monkeypatch.setattr(api_dsl, "D128_CLAIM_MIN_ROUNDS", 0)
    claims, execute = [], api_dsl.SdpaFwdDslSm90.execute
    monkeypatch.setattr(api_dsl.SdpaFwdDslSm90, "execute", lambda self, *a, **kw: claims.append(self.params.causal_claim) or execute(self, *a, **kw))
    q, k, v = (sm100._bhsd(2, h, 1280, 128, torch.bfloat16) for h in (8, 2, 2))
    o, lse = sdpa_fwd_wrapper_dsl_sm90(q, k, v, is_causal=True)
    assert claims == [1], claims
    o_ref, lse_ref = sm100._ref_sdpa_full(q, k, v, scale=1.0 / math.sqrt(128), is_causal=True, return_stats=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse.squeeze(-1), lse_ref, atol=2e-2, rtol=2e-2)


# --- The adapter's kernel flavor (issue #378) -------
#
# check_support picks its template once, first (config_sm90.pick_flavor over the flavors that have a
# file in api_dsl._SM90_KERNEL_FILES and own any pinned tile, given the declared features), then reads
# that flavor's tile for the tile, band and PackGQA checks; compile() loads the flavor's file under a
# per-flavor tag. Exact (128, 128) declarations D128 serves take D128; everything else takes D512.


class _TemplateNamed(Exception):
    """Raised by the loader spy: the adapter named its template, and the test stops there (no JIT)."""


def _spy_template_loads(monkeypatch, *, load=False):
    """Record the (file, tag) of each template load. By default stop there, before anything is traced; with ``load``
    hand it to the real loader, a module load with nothing traced (check_support's causal route no longer loads one: it
    reads the declared shape and the CTA count alone)."""
    from cudnn.sdpa.fwd import api_dsl

    loads, real = [], api_dsl._load_kernel_template

    def spy(filename, params, tag="template", part=None):
        loads.append((filename, tag))
        if load:
            return real(filename, params, tag, part=part)
        raise _TemplateNamed(filename)

    monkeypatch.setattr(api_dsl, "_load_kernel_template", spy)
    return loads


def _api_at(d, h_q=8, h_kv=8, s=96, b=2, stats=False, bias=None, **kw):
    """A dense SM90 adapter at head dims ``d`` (an int for D_QK == D_V, else a pair), optionally with Stats and an
    additive bias (``bias``: None, ``"io"`` for one in the Q/K/V dtype or ``"fp32"``)."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    d_qk, d_v = (d, d) if isinstance(d, int) else d
    q, k, v, o = (_bhsd(b, h, s, dim, torch.float16) for h, dim in ((h_q, d_qk), (h_kv, d_qk), (h_kv, d_v), (h_q, d_v)))
    lse = torch.empty(b, h_q, s, dtype=torch.float32, device="cuda") if stats else None
    if bias is not None:
        kw["sample_bias"] = torch.zeros(b, h_q, s, s, dtype=torch.float32 if bias == "fp32" else torch.float16, device="cuda")
    return SdpaFwdDslSm90(q, k, v, o, sample_lse=lse, **kw)


_D128_FILE, _D512_FILE = ("sm90/d128_f16_multi_q/kernel.py", "sdpa_fwd_sm90_d128"), ("sm90/f16_three_wg/kernel.py", "sdpa_fwd_sm90_d512")
_FLAVOR_CASES = [
    # What D128 serves, each taking it.
    pytest.param(128, {}, _D128_FILE, id="d128-dense"),
    pytest.param(128, dict(is_causal=True), _D128_FILE, id="d128-causal"),
    pytest.param(128, dict(is_causal=True, causal_bottom_right=True), _D128_FILE, id="d128-causal_br"),
    pytest.param(128, dict(stats=True, stats_log2=True), _D128_FILE, id="d128-stats_log2"),
    pytest.param(128, dict(h_kv=2), _D128_FILE, id="d128-gqa"),
    pytest.param(128, dict(scale_softmax=-0.5), _D128_FILE, id="d128-negative_scale"),
    pytest.param(128, dict(sched_policy=SCHED_LPT_L2), _D128_FILE, id="d128-lpt_l2"),
    pytest.param(128, dict(tile_m=128, tile_n=128), _D128_FILE, id="d128-own_tile"),
    pytest.param(128, dict(bias="io", is_causal=True), _D128_FILE, id="d128-io_bias"),
    pytest.param(128, dict(seq_q_lens_present=True, seq_kv_lens_present=True), _D128_FILE, id="d128-lengths"),
    # Vacuous bounds name no feature: a left bound at or beyond S_q + S_kv masks nothing.
    pytest.param(128, dict(is_causal=True, window_size_left=10**6), _D128_FILE, id="d128-vacuous_window"),
    # What D128 does not serve (config_sm90.D128_NOT_SERVED), each staying on D512.
    pytest.param(128, dict(has_sink=True), _D512_FILE, id="d128-sink"),
    pytest.param(128, dict(is_causal=True, window_size_left=16), _D512_FILE, id="d128-swa"),
    pytest.param(128, dict(is_causal=True, window_size_right=8), _D512_FILE, id="d128-right_band"),
    pytest.param(128, dict(b=1, thd=True), _D512_FILE, id="d128-thd"),
    # THD runs on D128 only on its pinned tile (config_sm90.D128_PINNED_ONLY).
    pytest.param(128, dict(b=2, thd=True, tile_m=128, tile_n=128), _D128_FILE, id="d128-thd_pinned"),
    pytest.param(128, dict(pack_gqa=True), _D512_FILE, id="d128-pack_gqa"),
    pytest.param(128, dict(split_kv=2), _D512_FILE, id="d128-split"),
    pytest.param(128, dict(bias="fp32"), _D512_FILE, id="d128-fp32_bias"),
    # A pinned tile names its flavor: the D512 body's 64/64 keeps a (128, 128) declaration on D512.
    pytest.param(128, dict(tile_m=64, tile_n=64), _D512_FILE, id="d128-d512_tile"),
    # Other head dims never take D128.
    pytest.param(512, {}, _D512_FILE, id="d512"),
    pytest.param((96, 128), {}, _D512_FILE, id="d96x128"),
    pytest.param((128, 96), {}, _D512_FILE, id="d128x96"),
]


@pytest.mark.parametrize("d, declared, expected", _FLAVOR_CASES)
def test_sm90_adapter_picks_d128_for_what_it_serves(monkeypatch, d, declared, expected):
    """The flavor is decided once, in check_support, and compile() loads exactly that file under its tag. check_support
    loads no template, causal D128 plans included: the causal route the shipped switches run on them
    (api_dsl.D128_PERSISTENT_CAUSAL_WALK 2, D128_CAUSAL_WALK_ROUTE on) reads the declared shape and the CTA count
    alone."""
    checked = _spy_template_loads(monkeypatch, load=True)
    api = _api_at(d, **declared)
    assert api.check_support() and api.flavor == ((128, 128) if expected == _D128_FILE else (512, 512))
    assert checked == [], checked
    loads = _spy_template_loads(monkeypatch)
    with pytest.raises(_TemplateNamed):
        api.compile()
    assert loads == [expected], loads


def test_sm90_batch_invariant_d128_refuses_per_batch_lengths(monkeypatch):
    """The batch-invariant D128 step does not clear the V tail past kv_len, so both the adapter and the template
    refuse per-batch lengths on it; the unpinned declaration keeps the 64/64 body, and plain D128 keeps lengths."""
    import dataclasses

    from cudnn.sdpa.fwd import config_sm90

    _spy_template_loads(monkeypatch)
    lengths = dict(seq_q_lens_present=True, seq_kv_lens_present=True)
    with pytest.raises(NotImplementedError, match="serves uniform lengths only"):
        _api_at(128, batch_invariant=True, tile_m=128, tile_n=128, **lengths).check_support()
    api = _api_at(128, batch_invariant=True, **lengths)
    assert api.check_support() and api.flavor == (512, 512)
    api = _api_at(128, tile_m=128, tile_n=128, **lengths)
    assert api.check_support() and api.flavor == (128, 128)
    params = dataclasses.replace(config_sm90.TemplateParams(), head_tile=128, batch_invariant=True, seq_kv_lens_present=True)
    with pytest.raises(ValueError, match="serves uniform lengths only"):
        config_sm90.validate_params(params, config_sm90.D128_FLAVOR)
    config_sm90.validate_params(dataclasses.replace(params, seq_kv_lens_present=False), config_sm90.D128_FLAVOR)


def test_sm90_adapter_tile_and_pack_gqa_messages_name_the_chosen_flavor(monkeypatch):
    """A pinned 128/128 tile names the D128 template: on a (128, 128) declaration D128 does not serve it
    is refused with the reason; at head dims D128 does not cover, and with a mixed tile, it meets D512's
    tile refusal; D512's PackGQA refusal keeps its message."""
    _spy_template_loads(monkeypatch)
    with pytest.raises(NotImplementedError, match="does not support tiles other than 64/64$"):
        _api_at(512, tile_m=128, tile_n=128).check_support()
    with pytest.raises(NotImplementedError, match="does not serve attention sinks$"):
        _api_at(128, tile_m=128, tile_n=128, has_sink=True).check_support()
    with pytest.raises(NotImplementedError, match="does not serve split-KV$"):
        _api_at(128, tile_m=128, tile_n=128, split_kv=2).check_support()
    with pytest.raises(NotImplementedError, match="does not serve an FP32 additive bias$"):
        _api_at(128, tile_m=128, tile_n=128, bias="fp32").check_support()
    with pytest.raises(NotImplementedError, match="does not support tiles other than 64/64$"):
        _api_at(128, tile_m=128, tile_n=64).check_support()
    with pytest.raises(NotImplementedError, match="SM90 D512 PackGQA requires a head ratio sharing a factor with tile_m=64$"):
        _api_at(512, h_q=3, h_kv=1, pack_gqa=True).check_support()
    with pytest.raises(NotImplementedError, match="SM90 D512 PackGQA requires a head ratio sharing a factor with tile_m=64$"):
        _api_at(128, h_q=3, h_kv=1, pack_gqa=True).check_support()


# --- The row's head-dim envelope, floored above the template's -------


@pytest.mark.parametrize(
    ("d_qk", "d_v", "served"),
    [(512, 512, True), (264, 504, True), (512, 264, True), (256, 512, False), (192, 128, True), (128, 128, True), (256, 256, True), (8, 8, False)],
    ids=["native", "both-inside", "v-inside", "at-floor", "d192x128", "d128", "d256", "tiny"],
)
def test_sm90_row_bounds_native_head_envelopes(d_qk, d_v, served):
    """Graph admission bounds padding separately for each native width."""
    from cudnn.sdpa.fwd import engines
    from cudnn.sdpa.fwd.config_sm90 import head_dims_mismatch

    why = engines.mismatch(_caps(_ROW), _facts(d_qk=d_qk, d_v=d_v))
    assert (why is None) is served, why
    assert head_dims_mismatch(d_qk, d_v) is None, "the template serves every one of these"


@pytest.mark.parametrize("bad", [0, 511, 520, True, 504.0], ids=["non-positive", "off-align", "over-tile", "bool", "float"])
def test_sm90_template_d_envelope_rejects(bad):
    """``config_sm90.head_dims_mismatch``, one case per guard clause, on either dim."""
    from cudnn.sdpa.fwd.config_sm90 import head_dims_mismatch

    for pair in ((bad, _D), (_D, bad)):
        assert "multiples of 8" in (head_dims_mismatch(*pair) or ""), pair


@pytest.mark.parametrize(
    ("over", "why"),
    [
        pytest.param(dict(dtype_qkv=0), "uniform FP16 or BF16", id="dtype"),
        pytest.param(dict(pack_gqa=True, qh_per_kh=3), "ratio sharing a factor with tile_m=64", id="pack-ratio"),
        pytest.param(dict(sched_policy=SCHED_LPT_L2 + 1), "NATURAL/LPT/LPT_L2", id="sched"),
        pytest.param(dict(thd_varlen=True, seq_kv_lens_present=True, sched_policy=SCHED_LPT), "natural single-tile work decoder", id="thd-sched"),
        pytest.param(dict(scale_mode=2), "scale mode must be positive, zero, or negative", id="scale-mode"),
        pytest.param(dict(thd_varlen=True), "requires seq_kv_lens_present", id="thd-meta"),
        pytest.param(dict(thd_varlen=True, seq_kv_lens_present=True, seq_q_lens_present=True), "seq_q_lens_present is dense-only", id="thd-seq-q"),
        pytest.param(dict(causal=True, window_right=4), "window_right holds only a widened right bound", id="causal-right"),
        pytest.param(dict(window_left=-1), r"window_left must be an integer in \[0, 2\*\*30\)", id="band-range"),
        pytest.param(dict(window_right=2.0), r"window_right must be an integer in \[1, 2\*\*30\)", id="band-type"),
        pytest.param(dict(bottom_right=True), "diagonal alignment needs a band bound", id="align-bare"),
        pytest.param(dict(causal=True, bottom_right=True), "repeats the alignment causal implies", id="align-repeat"),
    ],
)
def test_sm90_template_params_are_validated(over, why):
    """``validate_params`` runs once, at template import, on whatever the adapter built, so each
    branch fires only on a ROUTING bug -- and each rejects a specialization that would otherwise
    trace: a THD kernel with no metadata operand, a band bound the Int32 token coordinates cannot
    hold, an alignment spelled two ways. They are the record of what the kernel may be shown."""
    import dataclasses

    from cudnn.sdpa.fwd import config_sm90

    with pytest.raises(ValueError, match=why):
        config_sm90.validate_params(dataclasses.replace(config_sm90.TemplateParams(), **over))


@pytest.mark.parametrize(
    "declared",
    [
        pytest.param(dict(device_cc=(8, 9)), id="sm89"),
        pytest.param(dict(device_cc=(10, 0)), id="sm100"),
    ],
)
def test_sm90_row_declines_what_it_never_claimed(declared):
    """SM90 is exact cc9.0. Paged KV serves dense Q; THD paging remains declined."""
    from cudnn.sdpa.fwd import engines

    assert engines.mismatch(_caps(_ROW), _facts(**declared)) is not None
    if declared.get("has_paged_kv"):
        assert engines.mismatch(_caps(_ROW), _facts(**(declared | {"thd": False}))) is None


# --- Options the base adapter accepts and SM90 declines -------
#
# ``SdpaFwdDsl`` accepts every optional operand, so an adapter that cannot lower one declines it
# from ``check_support``. SM90 is half-only and ungated.


def test_sm90_declines_the_epilogue_gate(monkeypatch):
    """Row and adapter declare the gate the same way, and the adapter says so before any JIT."""
    from cudnn.sdpa.fwd import api_dsl, engines

    caps = _caps(_ROW)
    assert caps.epilogue_gate is False and caps.epilogue_gate_d_shapes is None
    assert engines.mismatch(caps, _facts()) is None, "the ungated control must be served"
    why = engines.mismatch(caps, _facts(gated=True))
    assert why is not None and "sigmoid(G)" in why, why

    monkeypatch.setattr(api_dsl, "_load_kernel_template", lambda *a, **k: pytest.fail("a gated plan reached the JIT"))
    with pytest.raises(NotImplementedError, match="epilogue gate"):
        _api(sample_gate=_bhsd(*_SHAPE, torch.float16)).check_support()


def test_sm90_half_plans_are_unchanged_by_has_amax_o():
    """The flag is quantized-path only: a half plan neither refuses it nor specializes on it."""
    default, off = _api(), _api(has_amax_o=False)
    assert default.check_support() and off.check_support()
    assert default.has_amax_o is True and off.has_amax_o is False
    assert default.params == off.params


def test_sm90_declines_an_amax_o_output():
    """The declared output is refused naming ONLY itself, not the FP8 inputs it used to be lumped with."""
    with pytest.raises(NotImplementedError, match=r"does not support an Amax_O output$"):
        _api(sample_amax_o=torch.empty(1, device="cuda", dtype=torch.float32)).check_support()


def test_sm90_declines_pv_bf16():
    """Hybrid PV BF16 is the pre-Rubin SM100 implementation's alone. SM90 refuses it natively:
    the shared table in test_sdpa_fwd_api_contract.py cannot cover SM90, whose uniform-dtype
    contract rejects that table's FP8 Q/K at construction, before ``check_support``."""
    with pytest.raises(NotImplementedError, match="PV BF16"):
        _api(pv_bf16=True).check_support()


@pytest.mark.parametrize(
    ("declared", "why"),
    [
        pytest.param(dict(paged_page_size=128, paged_max_seq_len_kv=256), "paged KV requires device KV lengths", id="paged-without-kv-lengths"),
        pytest.param(dict(pertensor_fp8=True), "does not support PV BF16 or per-tensor FP8 inputs other than E4M3 / E5M2", id="fp8"),
        pytest.param(dict(dtype=torch.float32), "Q/K/V/O other than FP16/BF16", id="qkv-dtype"),
        pytest.param(dict(dtype_o=torch.bfloat16), "an output dtype different from Q", id="o-dtype"),
        pytest.param(dict(softmax_precision=cudnn.data_type.BFLOAT16), "non-FP32 softmax precision", id="softmax-precision"),
        pytest.param(dict(split_kv=2, thd=True), "does not support THD split-KV", id="thd-split-kv"),
        pytest.param(dict(tile_m=128), "tiles other than 64/64", id="tile"),
        pytest.param(dict(cga=2), "CGA other than 1", id="cga"),
        pytest.param(dict(sched_policy=SCHED_LPT_L2 + 1), "only NATURAL/LPT/LPT_L2", id="sched"),
        pytest.param(dict(thd=True, pack_gqa=True), "THD PackGQA is not yet supported on SM90", id="thd-pack-gqa"),
        pytest.param(dict(thd=True, thd_stats_padded=True), "THD Stats must stay packed", id="thd-padded-stats"),
        pytest.param(dict(cu_seq_q_lens=True), "cumulative lengths are THD-only", id="dense-cu-lens"),
    ],
)
def test_sm90_declines_what_it_cannot_lower(declared, why):
    """The base accepts all of these, so an unserved one must be DECLINED, never quietly dropped:
    the knob half (tiles / CGA / split / scheduler) is the engine contract -- a knob is honored or
    the engine is ineligible -- and the rest would be a wrong answer. The THD three are the
    subtlest: packed Stats into a padded buffer (Rule S1), prefix sums read as lengths, a THD grid
    packed by a ratio its work decoder does not carry."""
    with pytest.raises(NotImplementedError, match=why):
        _api(**declared).check_support()


@pytest.mark.parametrize(
    ("declared", "why", "flavor"),
    [
        pytest.param(dict(tile_m=128, tile_n=128, split_kv=2), "does not serve split-KV", (512, 512), id="split-kv"),
        pytest.param(dict(cga=2), "CGA other than 1", (128, 128), id="cga"),
    ],
)
def test_sm90_d128_declines_the_knobs_it_cannot_honor(declared, why, flavor):
    """The knob half of the declines above at (128, 128): a split pinned on the 128 x 128 tile is refused with the D128
    template's reason (with no tile pinned the D512 body serves the split), and a CGA pin is refused on the flavor
    chosen first, D128 here, so neither is quietly dropped."""
    api = _api(d=128, **declared)
    with pytest.raises(NotImplementedError, match=why):
        api.check_support()
    assert api.flavor == flavor, api.flavor


def test_sm90_binds_only_the_layouts_it_can_address():
    """Rule 2: the declared strides ARE the kernel's tensor maps -- no BSHD gather stands between
    them -- so a layout the maps cannot express is refused, never silently copied or mis-addressed.
    The Stats store carries the same rule: packed THD Stats must be one of the two layouts Rule S1
    names, and a dense declaration must be dense_flex."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    b, h, s, d = 2, _SHAPE[1], _SHAPE[2], _D
    q, k, v, o = (_bhsd(b, h, s, d, torch.float16) for _ in range(4))
    stats = lambda stride: torch.empty(b * h * s * 2, dtype=torch.float32, device="cuda").as_strided((b, h, s), stride)  # noqa: E731
    # A padded last dim leaves the S stride off the 8-element (16-byte) TMA quantum.
    padded = torch.randn(b, h, s, d + 4, dtype=torch.float16, device="cuda")[..., :d]
    with pytest.raises(NotImplementedError, match="TMA strides must be 16-byte multiples"):
        SdpaFwdDslSm90(padded, k, v, o).check_support()
    # A broadcast batch: one storage row read by every batch, which dense_flex forbids outright.
    with pytest.raises(NotImplementedError, match="outside dense_flex"):
        SdpaFwdDslSm90(_bhsd(1, h, s, d, torch.float16).expand(b, h, s, d), k, v, o).check_support()
    for declared, stride, why in (
        (dict(thd=True), (h * s * 2, s * 2, 2), "token-major or head-major"),  # a padded sequence stride is neither
        ({}, (h * s, s, 0), "outside dense_flex"),
    ):
        with pytest.raises(NotImplementedError, match=why):
            SdpaFwdDslSm90(q, k, v, o, sample_lse=stats(stride), **declared).check_support()
    with pytest.raises(NotImplementedError, match="Stats other than FP32"):
        _api(sample_lse=torch.empty(*_SHAPE[:3], dtype=torch.float16, device="cuda")).check_support()


def test_sm90_declines_a_too_old_dsl(monkeypatch):
    """Rule 7: SM90's is the only forward adapter that raises ImportError here, naming the installed version."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.6.2")))
    with pytest.raises(ImportError, match=r"found 4\.6\.2"):
        _api().check_support()


@pytest.mark.parametrize("declared", [dict(causal_bottom_right=True), dict(window_size_left=16)], ids=["bottom-right", "sliding-window"])
def test_sm90_pending_s_q_above_s_kv_is_ranked_by_the_row_and_declined_at_build(declared):
    """A known row/adapter disagreement on D512, pinned on BOTH sides: ``mismatch`` has no unpadded
    S_q > S_kv rule there, so the row ranks the graph and the adapter declines it at build. This goes
    RED when the row learns the rule or the feature lands; convert it to a one-sided assertion (or a
    positive case) then. At (128, 128) the row declines the bottom-right case on the 128 x 128 tile
    (the next test)."""
    from cudnn.sdpa.fwd import engines

    facts = _facts(s_q=_SHAPE[2], s_kv=32, causal=True, bottom_right="causal_bottom_right" in declared, window_left=declared.get("window_size_left"))
    assert engines.mismatch(_caps(_ROW), facts) is None
    with pytest.raises(NotImplementedError, match="is not yet supported on SM90"):
        _api(s_kv=32, is_causal=True, **declared).check_support()


def test_sm90_d128_pending_s_q_above_s_kv_is_declined_by_the_row_and_at_build():
    """At (128, 128) the row declines unpadded bottom-right S_q > S_kv on the 128 x 128 tile with the adapter's own
    message, and the adapter declines it at build on D128, so neither side ranks or builds that plan. (A sliding window
    keeps the 64 x 64 tile: the 128 x 128 tile declines it.)"""
    from cudnn.sdpa.fwd import engines

    why = "unpadded bottom-right S_q > S_kv is not yet supported on SM90"
    facts = _facts(d_qk=128, d_v=128, s_q=_SHAPE[2], s_kv=32, causal=True, bottom_right=True)
    assert engines.mismatch(_caps("sdpa_fwd_sm90_d128_multi_q"), facts, engines.SdpaFwdKnobs(tile_m=128, tile_n=128)) == why
    with pytest.raises(NotImplementedError, match=why):
        _api(s_kv=32, d=128, is_causal=True, causal_bottom_right=True).check_support()


# --- Registration and the plans offered for the row -------


def test_sm90_fixed_bodies_have_stable_default_ids(monkeypatch):
    from cudnn.engines import manifest

    family = next(f for f in manifest.MANIFEST if f.name == "frost_sdpa_fwd")
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    expected = dict(zip(half_engine_names("sm90"), (20539, 20540, 20541)))
    assert all(family.offered_ids().get(name) == value for name, value in expected.items())
    assert "sdpa_fwd_prefill_sm90" not in family.slots and manifest.engine_for_id(20517) is None


def test_sm90_every_candidate_is_valid():
    """Every knob set the heuristics offer for the SM90 row is admissible on that row, deduplicated,
    bounded, and carries a tile its template runs: 64 x 64 everywhere and, on an exact (128, 128)
    graph the dedicated D128 template serves, its 128 x 128 sets first, unsplit and unpacked. THD
    narrows to NATURAL / unpacked: the adapter declines THD under LPT or PackGQA, so offering either
    would rank a plan that cannot build."""
    from cudnn.sdpa.fwd import engines
    from cudnn.sdpa.fwd.heuristics import _MAX_SETS_PER_ENGINE, recommend

    shape = dict(h_kv=2, s_q=1024, s_kv=8192, device_sm_count=132)
    dense, thd = _facts(causal=True, **shape), _facts(thd=True, padded=True, **shape)
    d128 = _facts(d_qk=128, d_v=128, causal=True, **shape)
    all_policies = {SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2}
    for facts, tiles, policies, packs in (
        (dense, {(64, 64)}, all_policies, {False, True}),
        (thd, {(64, 64)}, {SCHED_NATURAL}, {False}),
        (d128, {(128, 128), (64, 64)}, all_policies, {False, True}),
    ):
        plans = recommend("A", facts, _offered_ids())
        assert plans and len(plans) <= _MAX_SETS_PER_ENGINE and len({p.knobs for p in plans}) == len(plans), plans
        assert ((plans[0].knobs.tile_m, plans[0].knobs.tile_n) == (128, 128)) is ((128, 128) in tiles), plans[0]
        for plan in plans:
            knobs = plan.knobs
            owner = "sdpa_fwd_sm90_d128_multi_q" if knobs.tile_m == 128 else _ROW
            assert engines.mismatch(_caps(owner), facts, knobs) is None, knobs
            assert (knobs.tile_m, knobs.tile_n) in tiles and knobs.cga == 1, knobs
            assert 1 <= knobs.split_kv <= 65535 and (not facts.thd or knobs.split_kv == 1), knobs
            if (knobs.tile_m, knobs.tile_n) == (128, 128):
                assert knobs.split_kv == 1 and knobs.pack_gqa is False, knobs
            assert knobs.sched_policy in policies and knobs.pack_gqa in packs, knobs


def test_sm90_pack_gqa_uses_its_64_row_cta():
    """An SM90 grid tile is one 64-row CTA whatever the head dims (the D128 template's 128 x 128
    tile is never offered packed). Through the SM100 cluster chain the row answered 128 -- 256 at
    d192x128 -- so S_q = 96 led packed. Order only: both legs stay listed either way."""
    from cudnn.sdpa.fwd.heuristics import _pack_gqa_tile_q, recommend

    caps = _caps(_ROW)

    def sm90(**over):
        return _heuristic_facts(**{**dict(h_q=8, h_kv=1, s_q=96, d_qk=_D, d_v=_D, device_cc=(9, 0), device_sm_count=132), **over})

    for d_qk, d_v in ((512, 512), (264, 504), (192, 128)):
        assert _pack_gqa_tile_q(caps, sm90(d_qk=d_qk, d_v=d_v), 64, 1) == 64, (d_qk, d_v)
    assert {p.knobs.pack_gqa for p in recommend("A", sm90(d_qk=128, d_v=128), _offered_ids()) if p.knobs.tile_m == 128} == {False}

    def leads_packed(s_q):
        plans = recommend("A", sm90(s_q=s_q), _offered_ids())
        assert {p.knobs.pack_gqa for p in plans} == {True, False}, plans
        return plans[0].knobs.pack_gqa

    assert [leads_packed(s) for s in (32, 64, 96, 128)] == [True, False, True, False]


_LENGTH_CASES = [
    pytest.param(64, {}, (500, 700), True, id="d64"),
    pytest.param(64, dict(is_causal=True), (500, 700), True, id="d64-causal"),
    pytest.param(64, dict(is_causal=True), (512, 768), False, id="d64-causal_whole_tiles"),
    pytest.param(256, dict(is_causal=True, tile_m=64, tile_n=64), (500, 700), True, id="d256-three_wg-causal"),
    pytest.param((192, 128), dict(is_causal=True), (500, 700), True, id="d192x128-causal"),
    pytest.param((192, 128), {}, (500, 700), False, id="d192x128"),
]


@pytest.mark.parametrize("d, declared, lengths, shared", _LENGTH_CASES)
@torch_fork_set_rng(seed=0)
def test_sm90_sequence_lengths_share_one_compiled_artifact(monkeypatch, tmp_path, d, declared, lengths, shared):
    """A dense plan reads S_q and S_kv at launch, so two lengths build one artifact. D64 causal plans of whole-tile
    lengths and D192x128 non-causal plans keep S in the key. Every length matches the reference.
    A shared plan's second length loads from a private on-disk cache with compiles refused."""
    from cudnn.frost import compiled_cache
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90
    from cudnn.sdpa.fwd.kernels.sm90 import prepared_host

    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path))
    monkeypatch.setenv("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", "0")
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    compiled_cache.clear_memo()
    keys = []
    compile_cached = prepared_host.compile_cached
    monkeypatch.setattr(prepared_host, "compile_cached", lambda *a, **k: keys.append(k["cache_key"]) or compile_cached(*a, **k))
    d_qk, d_v = (d, d) if isinstance(d, int) else d
    for i, s in enumerate(lengths):
        q, k, v, o = (_bhsd(1, 2, s, dim, torch.bfloat16) for dim in (d_qk, d_qk, d_v, d_v))
        o.fill_(float("nan"))
        api = SdpaFwdDslSm90(q, k, v, o, scale_softmax=d_qk**-0.5, **declared)
        assert api.check_support()
        hits = compiled_cache.stats()["hits"]
        with compiled_cache.refuse_compiles() if shared and i else contextlib.nullcontext():
            api.compile()
        if shared and i:
            assert compiled_cache.stats()["hits"] > hits
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o)
        torch.cuda.synchronize()
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=declared.get("is_causal", False), scale=d_qk**-0.5
        )
        torch.testing.assert_close(o.float(), expected, atol=5e-2, rtol=3e-2)
    assert len(keys) == 2, keys
    assert (keys[0] == keys[1]) == shared, "a new sequence length recompiled the plan" if shared else "S left a static-S key"
