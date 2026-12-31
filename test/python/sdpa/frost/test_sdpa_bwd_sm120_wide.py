# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native SM120 wide backward qualification."""

import pytest
import torch
from d128_thd_test_utils import make_case, make_adapter, make_workspace, poison, check_case
from test_sdpa_bwd_thd_sm120 import _adapter_arguments
from frost_test_utils import _SM, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM not in (120, 121), reason="requires SM120 or SM121")]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dims", [(512, 512), (504, 248), (264, 8), (128, 384)])
@pytest.mark.parametrize("deterministic", [False, True])
def test_native_wide_thd(dtype, dims, deterministic):
    from cudnn.sdpa.bwd.api_dsl_sm120_wide import SdpaBwdDslSm120Wide

    case = make_case(
        (33, 0, 17), (19, 49, 0), heads=6, kv_heads=2, d_qk=dims[0], d_v=dims[1], dtype=dtype, causal=True, bottom_right=True, deterministic=deterministic
    )
    api = make_adapter(case, api_type=SdpaBwdDslSm120Wide)
    workspace = make_workspace(api.scratch_workspace_bytes())
    for _ in range(2):
        poison(case, workspace)
        api.execute(**_adapter_arguments(case), workspace=workspace.tensor)
        check_case(case, workspace)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("mask", ["full", "causal", "swa", "br_swa"])
def test_graph_wide_thd(dtype, deterministic, mask):
    from test_sdpa_bwd_thd_sm120 import _graph_case

    check_graph_wide_thd(dtype, deterministic, mask, _graph_case)


def check_graph_wide_thd(dtype, deterministic, mask, _graph_case):
    """A packed D512 graph with head-major Stats on the caller's engine: FP64 gradients over two executions."""
    case = make_case(
        (33, 0, 17),
        (19, 49, 0),
        heads=6,
        kv_heads=2,
        d_qk=512,
        d_v=512,
        dtype=dtype,
        causal=mask != "full",
        bottom_right=mask == "br_swa",
        deterministic=deterministic,
        window_left=7 if "swa" in mask else None,
        stats_layout="HN",
    )
    graph, _, pack, workspace = _graph_case(case)
    for _ in range(2):
        poison(case, workspace)
        graph.execute(pack, workspace.tensor)
        check_case(case, workspace)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("mask", ["full", "causal", "swa", "br_swa"])
@pytest.mark.parametrize("padded", [False, True])
def test_graph_wide_dense(dtype, deterministic, mask, padded):
    check_graph_wide_dense(dtype, deterministic, mask, padded, "sdpa_bwd_sm120_f16_two_subgroup")


def check_graph_wide_dense(
    dtype,
    deterministic,
    mask,
    padded,
    engine,
    *,
    b=2,
    sq=33,
    sk=49,
    d_qk=512,
    d_v=512,
    window_left=None,
    right_bound=None,
    scale=None,
    runtime_scale=False,
    graph_replay=False,
    check_delta_ws=False,
    seed=317,
    atol=None,
):
    """A dense wide graph on the caller's engine: strided storage, FP64 gradients, optional delta-only workspace and replay byte checks."""
    import cudnn
    from d128_thd_test_utils import reference_sequences, GRADS
    from frost_test_utils import select_engine

    h, hk = 6, 2
    causal = mask != "full"
    bottom_right = mask == "br_swa"
    if window_left is None and "swa" in mask:
        window_left = 7
    eff_scale = (d_qk**-0.5) if scale is None else scale
    lens_q = (sq - 7, 0) if (padded and b == 2) else (sq,) * b
    lens_k = (sk - 3, 0) if (padded and b == 2) else (sk,) * b
    seqs = reference_sequences(lens_q, lens_k, h, dtype, causal, seed, d_qk, d_v, hk, bottom_right, window_left, scale=eff_scale, right_bound=right_bound)
    bufs = {}
    bases = {}
    for role in ("q", "k", "v", "o", "do", *GRADS):
        is_q = role in ("q", "o", "do", "dq")
        heads, n, d = (h if is_q else hk), (sq if is_q else sk), (d_qk if role in ("q", "k", "dq", "dk") else d_v)
        base = torch.full((b, n, heads, d + 8), -7.0, device="cuda", dtype=dtype)
        buf = base[..., :d].transpose(1, 2)
        if role not in GRADS:
            buf.fill_(float("nan"))
            for bi, seq in enumerate(seqs):
                if seq[role].shape[0] > 0:
                    buf[bi, :, : seq[role].shape[0]].copy_(seq[role].transpose(0, 1))
        bufs[role], bases[role] = buf, base
    sb = torch.full((b, h, sq * 2, 1), float("nan"), device="cuda")
    bufs["stats"] = sb[:, :, ::2]
    for bi, seq in enumerate(seqs):
        if seq["stats"].shape[0] > 0:
            bufs["stats"][bi, :, : seq["stats"].shape[0], 0].copy_(seq["stats"].T)
    if padded:
        bufs["seq_q"] = torch.tensor(lens_q, dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
        bufs["seq_kv"] = torch.tensor(lens_k, dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    graph = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    refs = {r: graph.tensor_like(t, name=r) for r, t in bufs.items() if r not in GRADS}
    kw = dict(
        q=refs["q"],
        k=refs["k"],
        v=refs["v"],
        o=refs["o"],
        dO=refs["do"],
        stats=refs["stats"],
        use_causal_mask=causal and not bottom_right,
        use_causal_mask_bottom_right=bottom_right,
        diagonal_band_left_bound=(window_left + 1) if window_left is not None else None,
        diagonal_band_right_bound=right_bound,
        use_deterministic_algorithm=deterministic,
        use_padding_mask=padded,
        seq_len_q=refs.get("seq_q"),
        seq_len_kv=refs.get("seq_kv"),
    )
    if runtime_scale:
        refs["attn_scale"] = graph.tensor(name="attn_scale", dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
        bufs["attn_scale"] = torch.tensor([[[[eff_scale]]]], dtype=torch.float32, device="cpu")
        kw["attn_scale"] = refs["attn_scale"]
    else:
        kw["attn_scale"] = eff_scale
    outs = graph.sdpa_backward(**kw)
    for r, out in zip(GRADS, outs):
        out.set_output(True).set_dim(bufs[r].shape).set_stride(bufs[r].stride()).set_data_type(io)
        refs[r] = out
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])
    select_engine(graph, engine)
    graph.check_support()
    graph.build_plans()
    ws_size = graph.get_workspace_size()
    if check_delta_ws:
        assert ws_size == ((b * h * sq * 4 + 127) // 128) * 128
    workspace = make_workspace(ws_size)
    pack = {refs[r]: t for r, t in bufs.items()}
    eff_atol = (0.006 if dtype == torch.float16 else 0.035) if atol is None else atol
    previous = None
    reps = 3 if deterministic else (2 if graph_replay else 1)
    for rep in range(reps):
        workspace.tensor.fill_(0xFF)
        for r in GRADS:
            bufs[r].fill_(float("nan"))
        if graph_replay and rep == 1:
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture):
                graph.execute(pack, workspace.tensor)
            workspace.tensor.fill_(0xFF)
            for r in GRADS:
                bufs[r].fill_(float("nan"))
            capture.replay()
            capture.reset()
        else:
            graph.execute(pack, workspace.tensor)
        torch.cuda.synchronize()
        for r in GRADS:
            d = d_qk if r in ("dq", "dk") else d_v
            expected = torch.zeros(bufs[r].shape, dtype=torch.float64)
            for bi, seq in enumerate(seqs):
                if seq[r].shape[0] > 0:
                    expected[bi, :, : seq[r].shape[0]] = seq[r].transpose(0, 1)
            torch.testing.assert_close(bufs[r].cpu().double(), expected, atol=eff_atol, rtol=0.03)
            assert torch.all(bases[r][..., d:] == -7)
        if deterministic:
            from determinism_utils import snapshot, assert_bitwise

            if previous is not None:
                assert_bitwise({r: bufs[r] for r in GRADS}, previous, "deterministic wide dense")
            previous = snapshot({r: bufs[r] for r in GRADS})


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_deterministic_replay_batch_and_capture(dtype):
    from test_sdpa_bwd_thd_sm120 import _graph_case

    check_deterministic_replay_batch_and_capture(dtype, _graph_case, f"sdpa-sm120-wide-bwd-d512-gqa-swa-{dtype}")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [64, 256])
def test_packed_up_to_d256_deterministic_replay_batch_and_capture(dtype, d):
    """A deterministic request on a packed graph up to D256: the same replay, batch and capture checks on the body's flavor tiles."""
    from test_sdpa_bwd_thd_sm120 import _graph_case

    check_deterministic_replay_batch_and_capture(dtype, _graph_case, None, dims=(d, d))


def check_deterministic_replay_batch_and_capture(dtype, _graph_case, golden, dims=(512, 512)):
    """Replay, batch reordering and duplication, and changed-neighbor capture replay of the wide body on the caller's engine."""
    from d128_thd_test_utils import GRADS, copy_case_storage
    from determinism_utils import assert_bitwise, assert_golden, assert_replays

    options = dict(heads=6, kv_heads=2, d_qk=dims[0], d_v=dims[1], dtype=dtype, causal=True, bottom_right=True, window_left=7, deterministic=True)
    target = make_case((17,), (19,), **options).sequences[0]
    neighbor = make_case((17,), (19,), seed=151, **options).sequences[0]
    changed_neighbor = make_case((17,), (19,), seed=153, **options).sequences[0]
    expected = None
    for order in ([0], [0, 1, 0], [1, 0, 1], [0] * 129):
        sequences = [target if i == 0 else neighbor for i in order]
        case = make_case((17,) * len(order), (19,) * len(order), sequences=sequences, **options)
        graph, _, pack, workspace = _graph_case(case)
        target_index = order.index(0)

        def outputs(index):
            return {r: case.tensors[r][0, case.origins[r][index] : case.origins[r][index] + (17 if r == "dq" else 19)] for r in GRADS}

        def run():
            poison(case, workspace)
            graph.execute(pack, workspace.tensor)
            check_case(case, workspace)
            return outputs(target_index)

        got = assert_replays(run, repeats=3)
        if expected is None:
            expected = got
        for i, source in enumerate(order):
            if source == 0:
                assert_bitwise(outputs(i), expected, f"wide batch {len(order)} sequence {i}")
        if order == [0, 1, 0]:
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture):
                graph.execute(pack, workspace.tensor)
            changed = make_case((17,) * 3, (19,) * 3, sequences=[target, changed_neighbor, target], **options)
            copy_case_storage(case, changed)
            poison(case, workspace)
            capture.replay()
            check_case(case, workspace)
            assert_bitwise(outputs(0), expected, "wide changed-neighbor replay")
            assert_bitwise(outputs(2), expected, "wide duplicate replay")
            capture.reset()
    if golden is not None:
        assert_golden(golden, {r: target[r] for r in ("q", "k", "v", "o", "do", "stats")}, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("deterministic", [False, True])
def test_wide_rebind_and_changed_lengths_capture(dtype, deterministic):
    from d128_thd_test_utils import GRADS, copy_case_storage, variant_pack
    from determinism_utils import snapshot, assert_bitwise
    from test_sdpa_bwd_thd_sm120 import _graph_case

    options = dict(
        heads=6,
        kv_heads=2,
        d_qk=504,
        d_v=248,
        dtype=dtype,
        stats_layout="HN",
        causal=True,
        bottom_right=True,
        window_left=17,
        deterministic=deterministic,
        envelope=(129, 129),
        capacities=(512, 512),
    )
    old = make_case((33, 0, 17), (19, 65, 0), **options)
    fresh = make_case((1, 65, 0), (49, 0, 33), seed=151, layout_shift=7, **options)
    changed = make_case((0, 97, 1), (19, 0, 65), seed=153, layout_shift=13, **options)
    graph, refs, pack, workspace = _graph_case(old)
    fresh_workspace = make_workspace(graph.get_workspace_size())
    graph.execute(pack, workspace.tensor)
    check_case(old, workspace)
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        graph.execute(pack, workspace.tensor)
    poison(fresh, fresh_workspace)
    graph.execute(variant_pack(fresh, refs), fresh_workspace.tensor)
    check_case(fresh, fresh_workspace)
    untouched = snapshot({r: fresh.tensors[r] for r in GRADS})
    copy_case_storage(old, changed)
    for _ in range(3):
        poison(old, workspace)
        capture.replay()
        check_case(old, workspace)
    assert_bitwise({r: fresh.tensors[r] for r in GRADS}, untouched, "wide retained replay changed fresh bindings")
    capture.reset()


@pytest.mark.parametrize(
    "cfg",
    [
        dict(
            name="d504x248_bf16_br_swa_pad",
            b=2,
            sq=41,
            sk=37,
            d_qk=504,
            d_v=248,
            dtype=torch.bfloat16,
            mask="br_swa",
            window_left=9,
            padded=True,
        ),
        dict(name="d128x384_dv_gt_dqk", b=1, sq=45, sk=53, d_qk=128, d_v=384, dtype=torch.float16, mask="swa", window_left=7),
        dict(
            name="d576x512_bf16_mla_pad",
            b=2,
            sq=37,
            sk=41,
            d_qk=576,
            d_v=512,
            dtype=torch.bfloat16,
            mask="br_swa",
            window_left=9,
            padded=True,
            deterministic=True,
        ),
        dict(name="d576x512_fp16_mla", b=1, sq=65, sk=65, d_qk=576, d_v=512, dtype=torch.float16, mask="causal"),
        dict(name="d512_neg_scale", b=1, sq=33, sk=49, d_qk=512, d_v=512, dtype=torch.bfloat16, mask="br_swa", window_left=7, scale=-0.1),
        dict(name="d512_zero_scale", b=1, sq=33, sk=49, d_qk=512, d_v=512, dtype=torch.bfloat16, mask="br_swa", window_left=7, scale=0.0),
        dict(name="d512_runtime_zero", b=1, sq=33, sk=49, d_qk=512, d_v=512, dtype=torch.bfloat16, mask="causal", scale=0.0, runtime_scale=True),
        dict(
            name="d512_right_band_br",
            b=1,
            sq=33,
            sk=49,
            d_qk=512,
            d_v=512,
            dtype=torch.bfloat16,
            mask="br_swa",
            window_left=5,
            right_bound=4,
        ),
        dict(name="d512_window_zero", b=1, sq=33, sk=33, d_qk=512, d_v=512, dtype=torch.bfloat16, mask="full", window_left=0),
        dict(name="d512_single_query", b=1, sq=1, sk=33, d_qk=512, d_v=512, dtype=torch.bfloat16, mask="br_swa"),
        dict(name="d512_graph_replay_det", b=2, sq=65, sk=65, d_qk=512, d_v=512, dtype=torch.bfloat16, mask="causal", deterministic=True, graph_replay=True),
    ],
    ids=lambda c: c["name"],
)
def test_graph_wide_dense_8warp_edges(cfg):
    """Dense SM120 8-warp wide backward edge cases and delta-only workspace check."""
    dtype = cfg["dtype"]
    check_graph_wide_dense(
        dtype,
        cfg.get("deterministic", False),
        cfg["mask"],
        cfg.get("padded", False),
        "sdpa_bwd_sm120_f16_two_subgroup",
        b=cfg["b"],
        sq=cfg["sq"],
        sk=cfg["sk"],
        d_qk=cfg["d_qk"],
        d_v=cfg["d_v"],
        window_left=cfg.get("window_left"),
        right_bound=cfg.get("right_bound"),
        scale=cfg.get("scale"),
        runtime_scale=cfg.get("runtime_scale", False),
        graph_replay=cfg.get("graph_replay", False),
        check_delta_ws=True,
        seed=421,
        atol=0.008 if dtype == torch.float16 else 0.035,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dims", [(512, 512), (576, 512)])
def test_graph_wide_dense_deterministic_batch_and_capture(dtype, dims):
    """Dense 8-warp wide backward keeps raw gradient bytes across replay, batch split/reorder/duplicate, fresh allocations, and changed-neighbor capture."""
    import cudnn
    from d128_thd_test_utils import GRADS, reference_sequences
    from determinism_utils import assert_bitwise, snapshot
    from frost_test_utils import select_engine

    h, hk, sq, sk = 6, 2, 33, 49
    d_qk, d_v = dims
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    target = reference_sequences((sq,), (sk,), h, dtype, True, 521, d_qk, d_v, hk, True, 7)[0]
    neighbor = reference_sequences((sq,), (sk,), h, dtype, True, 523, d_qk, d_v, hk, True, 7)[0]
    changed_neighbor = reference_sequences((sq,), (sk,), h, dtype, True, 527, d_qk, d_v, hk, True, 7)[0]
    atol = 0.008 if dtype == torch.float16 else 0.035
    expected = None

    def stage(seqs):
        b = len(seqs)
        bufs = {}
        for role in ("q", "k", "v", "o", "do", *GRADS):
            is_q = role in ("q", "o", "do", "dq")
            heads, n, d = (h if is_q else hk), (sq if is_q else sk), (d_qk if role in ("q", "k", "dq", "dk") else d_v)
            buf = torch.empty((b, n, heads, d), device="cuda", dtype=dtype).transpose(1, 2)
            if role not in GRADS:
                for bi, seq in enumerate(seqs):
                    buf[bi].copy_(seq[role].transpose(0, 1))
            bufs[role] = buf
        bufs["stats"] = torch.empty((b, h, sq, 1), device="cuda", dtype=torch.float32)
        for bi, seq in enumerate(seqs):
            bufs["stats"][bi, :, :, 0].copy_(seq["stats"].T)
        return bufs

    for order in ([0], [0, 1, 0], [1, 0, 1]):
        seqs = [target if i == 0 else neighbor for i in order]
        bufs = stage(seqs)
        graph = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        refs = {r: graph.tensor_like(t, name=r) for r, t in bufs.items() if r not in GRADS}
        outs = graph.sdpa_backward(
            q=refs["q"],
            k=refs["k"],
            v=refs["v"],
            o=refs["o"],
            dO=refs["do"],
            stats=refs["stats"],
            attn_scale=d_qk**-0.5,
            use_causal_mask_bottom_right=True,
            diagonal_band_left_bound=8,
            use_deterministic_algorithm=True,
        )
        for r, out in zip(GRADS, outs):
            out.set_output(True).set_dim(bufs[r].shape).set_stride(bufs[r].stride()).set_data_type(io)
            refs[r] = out
        graph.validate()
        graph.build_operation_graph()
        graph.create_execution_plans([cudnn.heur_mode.A])
        select_engine(graph, "sdpa_bwd_sm120_f16_two_subgroup")
        graph.check_support()
        graph.build_plans()
        ws = make_workspace(graph.get_workspace_size())
        pack = {refs[r]: t for r, t in bufs.items()}
        for rep in range(3):
            fresh = {r: torch.full_like(bufs[r], float("nan")) for r in GRADS} if rep > 0 else bufs
            run_pack = dict(pack)
            for r in GRADS:
                fresh[r].fill_(float("nan"))
                run_pack[refs[r]] = fresh[r]
            ws.tensor.fill_(0xFF)
            graph.execute(run_pack, ws.tensor)
            torch.cuda.synchronize()
            for r in GRADS:
                exp = torch.stack([s[r].transpose(0, 1) for s in seqs])
                torch.testing.assert_close(fresh[r].cpu().double(), exp, atol=atol, rtol=0.03)
            for bi, src in enumerate(order):
                if src == 0:
                    slice_grads = {r: fresh[r][bi] for r in GRADS}
                    if expected is None:
                        expected = snapshot(slice_grads)
                    else:
                        assert_bitwise(slice_grads, expected, f"dense wide batch {order} entry {bi}")
        if order == [0, 1, 0]:
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture):
                graph.execute(pack, ws.tensor)
            changed = stage([target, changed_neighbor, target])
            for role in ("q", "k", "v", "o", "do", "stats"):
                bufs[role].copy_(changed[role])
            ws.tensor.fill_(0xFF)
            for r in GRADS:
                bufs[r].fill_(float("nan"))
            capture.replay()
            torch.cuda.synchronize()
            assert_bitwise({r: bufs[r][0] for r in GRADS}, expected, "dense wide changed-neighbor replay[0]")
            assert_bitwise({r: bufs[r][2] for r in GRADS}, expected, "dense wide changed-neighbor replay[2]")
            capture.reset()
