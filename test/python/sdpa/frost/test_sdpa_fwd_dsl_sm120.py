# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""End-to-end tests for the FROST SM120 DSL SDPA-forward engine against a torch reference."""

from __future__ import annotations

import math

import pytest
import torch

from test_utils import torch_fork_set_rng
from frost_test_utils import make_dense_stats, requires_blackwell_geforce, requires_dsl, _dsl_installed


def _is_sm120() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    return (major, minor) in {(12, 0), (12, 1)}


pytestmark = pytest.mark.skipif(
    not _is_sm120(),
    reason="SM120 DSL SDPA engine requires an SM120 or SM121 device.",
)


def _require_dsl() -> None:
    try:
        import cudnn  # noqa: F401
        import cudnn.sdpa  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"SM120 DSL engine not available: {exc}")
    if not _dsl_installed():
        pytest.skip("cutlass/dsl not installed")


from frost_test_utils import select_engine as _select_engine, sm120_half_owner  # noqa: F401

# Exact in fp16/bf16/fp32: pre-fills O/Stats storages in the THD harness so
# no-op paths (t_q == 0) can assert the buffers came back untouched.
_THD_SENTINEL = 2048.0


def _bhsd(
    batch: int,
    heads: int,
    sequence: int,
    head_dim: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return logical BHSD backed by compact BSHD physical storage."""

    return torch.randn(
        batch,
        sequence,
        heads,
        head_dim,
        dtype=dtype,
        device="cuda",
    ).transpose(1, 2)


def _padded_bhsd(
    batch: int,
    heads: int,
    sequence: int,
    head_dim: int,
    dtype: torch.dtype,
    *,
    head_padding: int,
    sequence_padding: int,
    batch_padding: int,
    storage_offset: int = 0,
) -> torch.Tensor:
    """Return logical BHSD with independent padding between storage axes."""

    head_stride = head_dim + head_padding
    sequence_stride = heads * head_stride + sequence_padding
    batch_stride = sequence * sequence_stride + batch_padding
    shape = (batch, heads, sequence, head_dim)
    stride = (batch_stride, head_stride, sequence_stride, 1)
    storage_size = 1 + sum((size - 1) * axis_stride for size, axis_stride in zip(shape, stride))
    storage = torch.empty(storage_size + storage_offset, dtype=dtype, device="cuda")
    tensor = storage.as_strided(shape, stride, storage_offset=storage_offset)
    tensor.normal_()
    return tensor


def _ref_sdpa_full(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    is_causal: bool = False,
    causal_bottom_right: bool = False,
    window_size_left: int | None = None,
    window_size_right: int | None = None,
    seq_q_lens: torch.Tensor | None = None,
    seq_kv_lens: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """fp32 reference matching the SM120 DSL kernel's mask semantics.
    q/k/v are BHSD; GQA (h_q > h_kv) is handled by expanding K/V. ``sinks``
    is one logit per Q head, joining the softmax as a virtual column with no
    V row. ``window_size_right`` widens the diagonal to the right by R
    columns (inclusive; keep ``j <= lim + R``) — cuDNN's
    diagonal_band_right_bound, exclusive with ``is_causal``.
    """

    b, h_q, s_q, _ = q.shape
    _, h_kv, s_kv, _ = v.shape
    dev = q.device
    g = h_q // h_kv
    k_ref = k.repeat_interleave(g, dim=1).float()
    v_ref = v.repeat_interleave(g, dim=1).float()
    scores = torch.matmul(q.float(), k_ref.transpose(-1, -2)) * scale

    q_lens = seq_q_lens.flatten().to(torch.int64) if seq_q_lens is not None else torch.full((b,), s_q, dtype=torch.int64, device=dev)
    kv_lens = seq_kv_lens.flatten().to(torch.int64) if seq_kv_lens is not None else torch.full((b,), s_kv, dtype=torch.int64, device=dev)
    i = torch.arange(s_q, device=dev).view(1, 1, s_q, 1)
    j = torch.arange(s_kv, device=dev).view(1, 1, 1, s_kv)
    lim = i + (kv_lens - q_lens).view(b, 1, 1, 1) if causal_bottom_right else i
    masked = (i >= q_lens.view(b, 1, 1, 1)) | (j >= kv_lens.view(b, 1, 1, 1))
    if is_causal:
        masked = masked | (j > lim)
    if window_size_right is not None:
        masked = masked | (j > lim + window_size_right)
    if window_size_left is not None:
        masked = masked | (j < lim - window_size_left)
    scores = scores.masked_fill(masked, float("-inf"))

    if sinks is not None:
        sink_col = sinks.flatten().float().view(1, h_q, 1, 1).expand(b, h_q, s_q, 1)
        scores = torch.cat([scores, sink_col], dim=-1)
    probs = torch.softmax(scores, dim=-1).nan_to_num(0.0)[..., :s_kv]  # sink mass has no V row
    o = torch.matmul(probs, v_ref)
    if not return_stats:
        return o
    lse = torch.logsumexp(scores, dim=-1)  # fully-masked rows -> -inf (sink-less)
    # Rows at/past seq_len_q[b] trim to -inf even with a sink.
    lse = lse.masked_fill((i >= q_lens.view(b, 1, 1, 1)).squeeze(-1), float("-inf"))
    return o, lse


def _run_case(
    *,
    batch: int = 1,
    h_q: int = 4,
    h_kv: int = 4,
    s_q: int = 128,
    s_kv: int = 128,
    head_dim: int = 128,
    head_dim_v: int | None = None,
    dtype: torch.dtype = torch.float16,
    q_tile: int | None = None,
    kv_tile: int | None = None,
    is_causal: bool = False,
    causal_bottom_right: bool = False,
    window_size_left: int | None = None,
    window_size_right: int | None = None,
    seq_q_lens: torch.Tensor | None = None,
    seq_kv_lens: torch.Tensor | None = None,
    scale: float | None = None,
    with_sink: bool = False,
    check_stats: bool = False,
    stats_use_log2: bool = False,
    pack_gqa: bool | None = None,
    stats_layout: str = "contiguous",
) -> None:
    q = _bhsd(batch, h_q, s_q, head_dim, dtype)
    k = _bhsd(batch, h_kv, s_kv, head_dim, dtype)
    v = _bhsd(batch, h_kv, s_kv, head_dim if head_dim_v is None else head_dim_v, dtype)
    scale = 1.0 / math.sqrt(head_dim) if scale is None else scale
    sinks = torch.randn(1, h_q, 1, 1, dtype=torch.float32, device="cuda") if with_sink else None
    mask_kwargs = dict(
        is_causal=is_causal,
        causal_bottom_right=causal_bottom_right,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        seq_q_lens=seq_q_lens,
        seq_kv_lens=seq_kv_lens,
        sinks=sinks,
    )
    result = _run_dsl_graph(
        q,
        k,
        v,
        q_tile=q_tile,
        kv_tile=kv_tile,
        pack_gqa=pack_gqa,
        scale=scale,
        return_stats=check_stats,
        stats_use_log2=stats_use_log2,
        stats_layout=stats_layout,
        **mask_kwargs,
    )
    if check_stats:
        output, stats = result
        expected, expected_lse = _ref_sdpa_full(q, k, v, scale=scale, return_stats=True, **mask_kwargs)
        if stats_use_log2:
            expected_lse = expected_lse * math.log2(math.e)
        torch.testing.assert_close(stats.squeeze(-1), expected_lse, atol=2e-2, rtol=2e-2)
    else:
        output = result
        expected = _ref_sdpa_full(q, k, v, scale=scale, **mask_kwargs)
    torch.testing.assert_close(output.float(), expected, atol=0.1, rtol=5e-2)


def _apply_mask_kwargs(sdpa_kwargs, cudnn, *, is_causal, causal_bottom_right, window_size_left, window_size_right):
    """Translate the reference mask vocabulary into graph sdpa kwargs.

    A right bound makes the mask a diagonal BAND (with the requested
    alignment; a left bound rides along, cuDNN length L = offset W + 1);
    otherwise the causal / sliding-window flags apply.
    """
    if window_size_right is not None:
        sdpa_kwargs["diagonal_band_right_bound"] = window_size_right
        sdpa_kwargs["diagonal_alignment"] = cudnn.diagonal_alignment.BOTTOM_RIGHT if causal_bottom_right else cudnn.diagonal_alignment.TOP_LEFT
        if window_size_left is not None:
            sdpa_kwargs["diagonal_band_left_bound"] = window_size_left + 1
    else:
        if causal_bottom_right:
            sdpa_kwargs["use_causal_mask_bottom_right"] = True
        elif is_causal:
            sdpa_kwargs["use_causal_mask"] = True
        if window_size_left is not None:
            sdpa_kwargs["sliding_window_length"] = window_size_left + 1


def _run_dsl_graph(
    q_gpu: torch.Tensor,
    k_gpu: torch.Tensor,
    v_gpu: torch.Tensor,
    *,
    scale: float,
    o_gpu: torch.Tensor | None = None,
    is_causal: bool = False,
    causal_bottom_right: bool = False,
    window_size_left: int | None = None,
    window_size_right: int | None = None,
    seq_q_lens: torch.Tensor | None = None,
    seq_kv_lens: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    q_tile: int | None = None,
    kv_tile: int | None = None,
    pack_gqa: bool | None = None,
    return_stats: bool = False,
    stats_use_log2: bool = False,
    stats_layout: str = "contiguous",
    explicit_plan: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Build, select, and execute the SM120 FROST graph engine.

    Returns O, or ``(O, stats)`` with a ``(B, H, Sq, 1)`` fp32 stats tensor
    when ``return_stats`` is set. ``sinks`` is a ``(1, H, 1, 1)`` fp32
    per-Q-head sink-logit tensor.
    """

    _require_dsl()
    import cudnn

    from cudnn.sdpa.fwd.api_dsl import ws_align

    dtype = q_gpu.dtype
    io_dtype = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    if o_gpu is None:
        batch, heads, sequence, _ = q_gpu.shape
        head_dim_v = v_gpu.shape[3]
        o_gpu = torch.empty(batch, sequence, heads, head_dim_v, dtype=dtype, device="cuda").transpose(1, 2)

    graph = cudnn.pygraph(
        io_data_type=io_dtype,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    q = graph.tensor_like(q_gpu, name="q")
    k = graph.tensor_like(k_gpu, name="k")
    v = graph.tensor_like(v_gpu, name="v")
    sdpa_kwargs = {
        "name": "sdpa",
        "q": q,
        "k": k,
        "v": v,
        "generate_stats": return_stats,
        "attn_scale": scale,
    }
    if stats_use_log2:
        sdpa_kwargs["stats_use_log2"] = True
    variant_pack = {q: q_gpu, k: k_gpu, v: v_gpu}

    _apply_mask_kwargs(
        sdpa_kwargs,
        cudnn,
        is_causal=is_causal,
        causal_bottom_right=causal_bottom_right,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
    )
    if seq_q_lens is not None or seq_kv_lens is not None:
        assert seq_q_lens is not None and seq_kv_lens is not None
        seq_q = graph.tensor_like(seq_q_lens, name="seq_q")
        seq_kv = graph.tensor_like(seq_kv_lens, name="seq_kv")
        sdpa_kwargs.update(
            use_padding_mask=True,
            seq_len_q=seq_q,
            seq_len_kv=seq_kv,
        )
        variant_pack.update({seq_q: seq_q_lens, seq_kv: seq_kv_lens})
    if sinks is not None:
        sink_t = graph.tensor_like(sinks, name="sink")
        sdpa_kwargs["sink_token"] = sink_t
        variant_pack[sink_t] = sinks

    o, stats = graph.sdpa(**sdpa_kwargs)
    o.set_output(True).set_dim(o_gpu.shape).set_stride(o_gpu.stride())
    batch, heads, sequence, _ = q_gpu.shape
    stats_gpu = None
    if return_stats:
        assert stats is not None
        stats_gpu = make_dense_stats(batch, heads, sequence, stats_layout)
        stats.set_output(True).set_dim(stats_gpu.shape).set_stride(stats_gpu.stride())
        stats.set_data_type(cudnn.data_type.FLOAT)
        variant_pack[stats] = stats_gpu
    tiles = None
    if q_tile is not None or kv_tile is not None:
        tiles = (q_tile, kv_tile)

    graph.validate()
    graph.build_operation_graph()
    if explicit_plan:
        from cudnn.engines.manifest import engines_for
        from cudnn.sdpa.fwd.engines import SdpaFwdKnobs

        selected = next(engine for engine in engines_for(graph) if engine.name == sm120_half_owner(q_gpu.shape[3], v_gpu.shape[3], q_tile))
        knobs = SdpaFwdKnobs(cga=1, tile_m=q_tile, tile_n=kv_tile, sched_policy=0, split_kv=1, pack_gqa=pack_gqa)
        graph.create_execution_plan(selected.engine_id, knobs)
        graph.select_plan(0)
        plan = graph.plans[0]
    else:
        graph.create_execution_plans([cudnn.heur_mode.A])
        plan = _select_engine(graph, sm120_half_owner(q_gpu.shape[3], v_gpu.shape[3], tiles[0] if tiles else None), tiles=tiles, pack_gqa=pack_gqa)
    graph.check_support()
    graph.build_plans()
    # Native dense plans have no dummy LSE scratch. Split plans add the
    # partial O/LSE slabs; retained conversion layouts also declare their
    # existing compact Q/K/V/O buffers in caller-owned workspace.
    split_kv = plan.knobs.split_kv or 1
    expected_workspace = 0
    if split_kv > 1:
        b, h, s_q, _ = q_gpu.shape
        d_v = v_gpu.shape[-1]
        expected_workspace = ws_align(split_kv * b * s_q * h * d_v * q_gpu.element_size()) + ws_align(split_kv * b * h * s_q * 4)
    if graph._compiled_plans[graph._plan_index]._prepared is None:
        expected_workspace += sum(ws_align(t.numel() * t.element_size()) for t in (q_gpu, k_gpu, v_gpu, o_gpu) if not t.transpose(1, 2).is_contiguous())
    assert graph.get_workspace_size() == expected_workspace, (split_kv, graph.get_workspace_size(), expected_workspace)

    variant_pack[o] = o_gpu
    graph.execute(
        variant_pack,
        torch.empty(max(expected_workspace, 1), dtype=torch.uint8, device="cuda"),
    )
    torch.cuda.synchronize()
    if return_stats:
        return o_gpu, stats_gpu
    return o_gpu


def _pack_thd(seqs: list[torch.Tensor], s_max: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack per-sequence ``(1, H, L_i, D)`` tensors into THD storage.

    Returns ``(dense_view, storage, ragged_offset)``: the ``(B, H, S_max, D)``
    packed-stride view over dense-sized storage whose first ``T*H*D`` elements
    hold the packed tokens, the raw storage, and the ``(B+1, 1, 1, 1)`` int64
    element-unit offsets (``cu_tokens * H * D``).
    """

    b, h, d = len(seqs), seqs[0].shape[1], seqs[0].shape[3]
    cu = [0]
    for s in seqs:
        cu.append(cu[-1] + s.shape[2])
    storage = torch.zeros(b * s_max * h * d, dtype=seqs[0].dtype, device="cuda")
    packed = storage[: max(cu[-1], 1) * h * d].view(max(cu[-1], 1), h, d)
    for i, s in enumerate(seqs):
        packed[cu[i] : cu[i + 1]].copy_(s[0].permute(1, 0, 2))
    view = storage.as_strided((b, h, s_max, d), (s_max * h * d, d, h * d, 1))
    ro = (torch.tensor(cu, dtype=torch.int64, device="cuda") * h * d).view(b + 1, 1, 1, 1)
    return view, storage, ro


def _run_thd_case(
    *,
    seq_q_lens: list[int],
    seq_kv_lens: list[int],
    h_q: int = 8,
    h_kv: int = 8,
    head_dim: int = 64,
    head_dim_v: int | None = None,
    dtype: torch.dtype = torch.float16,
    is_causal: bool = False,
    causal_bottom_right: bool = False,
    window_size_left: int | None = None,
    window_size_right: int | None = None,
    with_sink: bool = False,
    check_stats: bool = False,
    stats_layout: str = "token_major",
    cu_lens: bool = False,
    nan_capacity_tail: bool = False,
    scale: float | None = None,
) -> None:
    """Run a THD (ragged) graph on the SM120 engine vs per-sequence references.

    ``stats_layout`` selects the ragged Stats declaration: ``token_major``
    (``[t, h]``, sequence stride ``h_q``) or ``head_major`` (``[h, t]``,
    sequence stride 1 with a padded token-capacity head stride — FlashAttention's
    ``softmax_lse`` layout, mirroring PR #462's harness convention).
    """

    _require_dsl()
    import cudnn

    batch = len(seq_q_lens)
    s_q_max = max(max(seq_q_lens), 1)
    s_kv_max = max(max(seq_kv_lens), 1)
    d_v = head_dim if head_dim_v is None else head_dim_v
    scale = 1.0 / math.sqrt(head_dim) if scale is None else scale
    q_seqs = [_bhsd(1, h_q, max(n, 1), head_dim, dtype)[:, :, :n] for n in seq_q_lens]
    k_seqs = [_bhsd(1, h_kv, max(n, 1), head_dim, dtype)[:, :, :n] for n in seq_kv_lens]
    v_seqs = [_bhsd(1, h_kv, max(n, 1), d_v, dtype)[:, :, :n] for n in seq_kv_lens]
    q_view, q_storage, q_ro = _pack_thd([s.contiguous() for s in q_seqs], s_q_max)
    k_view, k_storage, k_ro = _pack_thd([s.contiguous() for s in k_seqs], s_kv_max)
    v_view, v_storage, v_ro = _pack_thd([s.contiguous() for s in v_seqs], s_kv_max)
    if nan_capacity_tail:
        # A THD caller binds K/V at buffer CAPACITY; rows in [total, capacity)
        # were never written. NaN-poison them.
        t_q = sum(seq_q_lens)
        t_kv = sum(seq_kv_lens)
        q_storage[t_q * h_q * head_dim :] = float("nan")
        k_storage[t_kv * h_kv * head_dim :] = float("nan")
        v_storage[t_kv * h_kv * d_v :] = float("nan")
    o_view, o_storage, o_ro = _pack_thd([torch.zeros(1, h_q, max(n, 1), d_v, dtype=dtype, device="cuda")[:, :, :n] for n in seq_q_lens], s_q_max)
    # SENTINEL fill: the kernel writes every valid packed O token (compared
    # against the reference below); everything else — the whole buffer when
    # t_q == 0 — must come back untouched.
    o_storage.fill_(_THD_SENTINEL)
    sq_t = torch.tensor(seq_q_lens, dtype=torch.int32, device="cuda").view(batch, 1, 1, 1)
    skv_t = torch.tensor(seq_kv_lens, dtype=torch.int32, device="cuda").view(batch, 1, 1, 1)

    # cu_lens: bind the (B+1,) prefix-sum form (cu_seq_len_q/kv, cuDNN 9.24+)
    # instead of per-batch lengths.
    def _prefix(lens):
        cu = [0]
        for n in lens:
            cu.append(cu[-1] + n)
        return torch.tensor(cu, dtype=torch.int32, device="cuda").view(batch + 1, 1, 1, 1)

    cuq_t, cukv_t = (_prefix(seq_q_lens), _prefix(seq_kv_lens)) if cu_lens else (None, None)
    sinks = torch.randn(1, h_q, 1, 1, dtype=torch.float32, device="cuda") if with_sink else None

    io_dtype = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    graph = cudnn.pygraph(io_data_type=io_dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq = graph.tensor_like(q_view, name="q")
    tk = graph.tensor_like(k_view, name="k")
    tv = graph.tensor_like(v_view, name="v")
    rq = graph.tensor_like(q_ro, name="q_ro")
    rk = graph.tensor_like(k_ro, name="k_ro")
    rv = graph.tensor_like(v_ro, name="v_ro")
    ro = graph.tensor_like(o_ro, name="o_ro")
    tq.set_ragged_offset(rq)
    tk.set_ragged_offset(rk)
    tv.set_ragged_offset(rv)
    sq = graph.tensor_like(cuq_t, name="cu_seq_q") if cu_lens else graph.tensor_like(sq_t, name="seq_q")
    skv = graph.tensor_like(cukv_t, name="cu_seq_kv") if cu_lens else graph.tensor_like(skv_t, name="seq_kv")
    sdpa_kwargs = dict(
        name="sdpa",
        q=tq,
        k=tk,
        v=tv,
        generate_stats=check_stats,
        attn_scale=scale,
        use_padding_mask=True,
    )
    if cu_lens:
        sdpa_kwargs.update(cu_seq_len_q=sq, cu_seq_len_kv=skv)
    else:
        sdpa_kwargs.update(seq_len_q=sq, seq_len_kv=skv)
    _apply_mask_kwargs(
        sdpa_kwargs,
        cudnn,
        is_causal=is_causal,
        causal_bottom_right=causal_bottom_right,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
    )
    variant_pack = {
        tq: q_view,
        tk: k_view,
        tv: v_view,
        rq: q_ro,
        rk: k_ro,
        rv: v_ro,
        ro: o_ro,
        sq: (cuq_t if cu_lens else sq_t),
        skv: (cukv_t if cu_lens else skv_t),
    }
    if sinks is not None:
        st = graph.tensor_like(sinks, name="sink")
        sdpa_kwargs["sink_token"] = st
        variant_pack[st] = sinks
    o, stats = graph.sdpa(**sdpa_kwargs)
    o.set_output(True).set_dim(list(o_view.shape)).set_stride(list(o_view.stride()))
    o.set_ragged_offset(ro)
    variant_pack[o] = o_view
    stats_storage = None
    t_cap = max(64, -(-sum(seq_q_lens) // 64) * 64)
    if check_stats:
        assert stats is not None
        stats.set_output(True)
        stats.set_data_type(cudnn.data_type.FLOAT)
        if stats_layout == "head_major":
            # [h, t]: tokens contiguous within a head, heads strided by the
            # padded token capacity; offsets = cu_q * stride_s = cu_q.
            stats_storage = torch.full((h_q * t_cap,), _THD_SENTINEL, dtype=torch.float32, device="cuda")
            stats.set_dim((batch, h_q, s_q_max, 1)).set_stride((h_q * t_cap, t_cap, 1, 1))
            stats_ro_t = (q_ro.flatten() // (head_dim * h_q)).view(batch + 1, 1, 1, 1).contiguous()
        else:
            # [t, h]: heads contiguous within a token; offsets = cu_q * h_q.
            stats_storage = torch.full((batch * s_q_max * h_q,), _THD_SENTINEL, dtype=torch.float32, device="cuda")
            stats.set_dim((batch, h_q, s_q_max, 1)).set_stride((s_q_max * h_q, 1, h_q, 1))
            stats_ro_t = (q_ro.flatten() // head_dim).view(batch + 1, 1, 1, 1).contiguous()
        stats_ro = graph.tensor_like(stats_ro_t, name="stats_ro")
        stats.set_ragged_offset(stats_ro)
        variant_pack[stats_ro] = stats_ro_t
        variant_pack[stats] = stats_storage

    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])
    _select_engine(graph, sm120_half_owner(head_dim, d_v))
    graph.check_support()
    graph.build_plans()
    workspace = torch.empty(max(1, graph.get_workspace_size()), dtype=torch.uint8, device="cuda")
    graph.execute(variant_pack, workspace)
    torch.cuda.synchronize()

    cu = [0]
    for n in seq_q_lens:
        cu.append(cu[-1] + n)
    if cu[-1] == 0:
        # No query token exists anywhere (t_q == 0): execute must be a
        # complete no-op — the sentinel-filled O and ragged Stats storages
        # come back untouched.
        assert (o_storage == _THD_SENTINEL).all(), "t_q == 0 wrote to O"
        if check_stats:
            assert (stats_storage == _THD_SENTINEL).all(), "t_q == 0 wrote to the ragged Stats"
        return
    packed_o = o_storage[: cu[-1] * h_q * d_v].view(max(cu[-1], 1), h_q, d_v)
    if nan_capacity_tail:
        n_nan = int(torch.isnan(packed_o).sum())
        assert n_nan == 0, f"{n_nan} NaNs in O -- the K/V capacity tail reached BMM2"
    if check_stats and stats_layout == "head_major":
        packed_stats = stats_storage.view(h_q, t_cap)  # (H, head_stride); tokens at [:, cu[i]:cu[i+1]]
    elif check_stats:
        packed_stats = stats_storage[: cu[-1] * h_q].view(max(cu[-1], 1), h_q)  # (T, H)
    else:
        packed_stats = None
    for i, (nq, _nkv) in enumerate(zip(seq_q_lens, seq_kv_lens)):
        if nq == 0:
            continue
        got = packed_o[cu[i] : cu[i + 1]].permute(1, 0, 2).unsqueeze(0).float()
        ref = _ref_sdpa_full(
            q_seqs[i],
            k_seqs[i],
            v_seqs[i],
            scale=scale,
            is_causal=is_causal,
            causal_bottom_right=causal_bottom_right,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
            sinks=sinks,
            return_stats=check_stats,
        )
        expected, expected_lse = ref if check_stats else (ref, None)
        torch.testing.assert_close(got, expected, atol=0.1, rtol=5e-2)
        if check_stats:
            if stats_layout == "head_major":
                got_lse = packed_stats[:, cu[i] : cu[i + 1]].unsqueeze(0)  # (H, T_i) -> (1, H, T_i)
            else:
                got_lse = packed_stats[cu[i] : cu[i + 1]].t().unsqueeze(0)  # (T_i, H) -> (1, H, T_i)
            torch.testing.assert_close(got_lse, expected_lse, atol=2e-2, rtol=2e-2)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("is_causal", [False, True], ids=["dense", "causal"])
@torch_fork_set_rng(seed=0)
def test_sdpa_fwd_dsl_sm120_graph_api(dtype: torch.dtype, is_causal: bool):
    """Execute the SM100-overlap workload through the selected SM120 engine."""

    batch, heads, sequence, head_dim = 2, 8, 256, 256
    scale = 1.0 / math.sqrt(head_dim)
    q = _bhsd(batch, heads, sequence, head_dim, dtype)
    k = _bhsd(batch, heads, sequence, head_dim, dtype)
    v = _bhsd(batch, heads, sequence, head_dim, dtype)

    output = _run_dsl_graph(q, k, v, scale=scale, is_causal=is_causal, kv_tile=64)
    expected = _ref_sdpa_full(q, k, v, scale=scale, is_causal=is_causal)
    torch.testing.assert_close(output.float(), expected, atol=0.1, rtol=5e-2)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@torch_fork_set_rng(seed=120256)
def test_dsl_sm120_d256_output_replay(dtype):
    """An incomplete row group and a half-live final column group still need all four lanes."""
    from determinism_utils import assert_bitwise, assert_replays

    _require_dsl()
    q = _bhsd(2, 12, 67, 256, dtype)
    k = _bhsd(2, 2, 137, 256, dtype)
    v = _bhsd(2, 2, 137, 248, dtype)
    lengths = torch.tensor([59, 67], dtype=torch.int32, device="cuda")
    kv_lengths = torch.tensor([93, 137], dtype=torch.int32, device="cuda")
    kwargs = dict(scale=256**-0.5, is_causal=True, seq_q_lens=lengths, seq_kv_lens=kv_lengths)

    def run():
        # The eight padding elements after each V-width row catch stores past column 247.
        buf = torch.full((2, 67, 12, 256), 2048.0, dtype=dtype, device="cuda")
        out = buf[..., :248].transpose(1, 2)
        o, stats = _run_dsl_graph(q, k, v, o_gpu=out, q_tile=64, kv_tile=64, pack_gqa=True, explicit_plan=True, return_stats=True, **kwargs)
        assert (buf[..., 248:] == 2048).all()
        return {"o": o, "lse": stats.squeeze(-1)}

    result = assert_replays(run)
    ref, lse = _ref_sdpa_full(q, k, v, return_stats=True, **kwargs)
    torch.testing.assert_close(result["o"].float(), ref, atol=0.1, rtol=5e-2)
    torch.testing.assert_close(result["lse"], lse, atol=2e-2, rtol=2e-2)
    assert torch.count_nonzero(result["o"][0, :, 59:]) == 0
    for x in (q, k, v, lengths, kv_lengths):
        x[1].zero_()
    assert_bitwise({name: x[:1] for name, x in run().items()}, {name: x[:1] for name, x in result.items()}, "neighbor changed")


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("gpu_exclusive")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_dsl_sm120_d256_paged_refill_warm(dtype):
    from test_sdpa_fwd_paged_sm120 import _case, _check
    from warm_stress import StressCase, assert_warm_stress

    g, nodes, bufs, workspace, o_storage, stats_storage = _case(
        dtype, 2, 256, True, False, h=16, sq=2048, dims=(256, 256), tile_m=128, tile_n=64, explicit_plan=True, independent_tables=True
    )
    pack = {nodes[name]: tensor for name, tensor in bufs.items()}

    def execute():
        g.execute(pack, workspace)

    execute()
    _check(bufs, 256)
    # Request zero has 259 live keys across five KV tiles. Request one has no keys.
    assert_warm_stress(
        StressCase(
            "SM120 D256 paged K/V refills",
            execute,
            {"o_storage": o_storage, "stats_storage": stats_storage},
            thread_blocks=2 * 16 * (2048 // 128),
            refills_per_launch=4,
        ),
        warm=256,
        poisoned=256,
    )


@pytest.mark.L0
@pytest.mark.parametrize("dtype,tile_m,page", [(torch.bfloat16, 128, 16), (torch.float16, 64, 32)])
@torch_fork_set_rng(seed=120257)
def test_dsl_sm120_d256_paged_thd_refill(dtype, tile_m, page):
    """Exercise repeated K and V barrier phases with independent page tables and partial final pages."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120
    from determinism_utils import assert_replays

    q_lens, kv_lens = [131, 67], [327, 193]
    ql, kl = (torch.tensor(lengths, dtype=torch.int32, device="cuda") for lengths in (q_lens, kv_lens))
    q = _bhsd(2, 8, max(q_lens), 256, dtype)
    blocks = math.ceil(max(kv_lens) / page)
    k, v = (_bhsd(2 * blocks, 2, page, 256, dtype) for _ in range(2))
    kt, vt = (torch.randperm(2 * blocks, device="cuda", dtype=torch.int32).view(2, blocks) for _ in range(2))
    out = torch.empty_like(q)
    lse = torch.empty(2, max(q_lens), 8, device="cuda")
    api = SdpaFwdDslSm120(
        q,
        k,
        v,
        out,
        lse.transpose(1, 2),
        thd=True,
        is_causal=True,
        causal_bottom_right=True,
        seq_kv_lens_present=True,
        paged_page_size=page,
        paged_max_seq_len_kv=page * blocks,
        tile_m=tile_m,
        tile_n=64,
        pack_gqa=False,
        split_kv=1,
    )
    assert api.check_support()
    api.compile()
    ws = torch.empty(max(1, api.scratch_workspace_bytes()), dtype=torch.uint8, device="cuda")
    total = sum(q_lens)

    def run():
        out.fill_(-123)
        stats = lse.fill_(-123).view(-1, 8)
        api.execute(q, k, v, out, stats, seq_q_lens=ql, seq_kv_lens=kl, block_table=kt, block_table_v=vt, workspace=ws)
        packed = out.transpose(1, 2).view(-1, 8, 256)
        assert (packed[total:] == -123).all() and (stats[total:] == -123).all()
        return {"o": packed[:total], "lse": stats[:total]}

    actual = assert_replays(run)
    qflat = q.transpose(1, 2).view(-1, 8, 256)
    offset = 0
    for b, (nq, nk) in enumerate(zip(q_lens, kv_lens)):
        qs = qflat[offset : offset + nq].transpose(0, 1).unsqueeze(0)
        ks, vs = (pool[table[b].long()].transpose(0, 1).reshape(1, 2, -1, 256)[:, :, :nk] for pool, table in ((k, kt), (v, vt)))
        ref, stats = _ref_sdpa_full(qs, ks, vs, scale=256**-0.5, is_causal=True, causal_bottom_right=True, return_stats=True)
        torch.testing.assert_close(actual["o"][offset : offset + nq].float(), ref[0].transpose(0, 1), atol=0.1, rtol=5e-2)
        torch.testing.assert_close(actual["lse"][offset : offset + nq], stats[0].T, atol=2e-2, rtol=2e-2)
        offset += nq


@pytest.mark.L0
@torch_fork_set_rng(seed=1)
def test_dsl_sm120_graph_api_padded_gqa():
    """Execute a padded GQA graph through the same Unified SDPA path as SM100."""

    batch, h_q, h_kv, s_q, s_kv, head_dim = 2, 8, 1, 96, 144, 64
    scale = 1.0 / math.sqrt(head_dim)
    q = _padded_bhsd(
        batch,
        h_q,
        s_q,
        head_dim,
        torch.float16,
        head_padding=8,
        sequence_padding=16,
        batch_padding=24,
    )
    k = _padded_bhsd(
        batch,
        h_kv,
        s_kv,
        head_dim,
        torch.float16,
        head_padding=16,
        sequence_padding=24,
        batch_padding=32,
    )
    v = _padded_bhsd(
        batch,
        h_kv,
        s_kv,
        head_dim,
        torch.float16,
        head_padding=24,
        sequence_padding=32,
        batch_padding=40,
    )
    output = _padded_bhsd(
        batch,
        h_q,
        s_q,
        head_dim,
        torch.float16,
        head_padding=32,
        sequence_padding=40,
        batch_padding=48,
    )
    seq_q_lens = torch.tensor([93, 51], dtype=torch.int32, device="cuda").view(batch, 1, 1, 1)
    seq_kv_lens = torch.tensor([137, 79], dtype=torch.int32, device="cuda").view(batch, 1, 1, 1)

    result = _run_dsl_graph(
        q,
        k,
        v,
        scale=scale,
        o_gpu=output,
        is_causal=True,
        causal_bottom_right=True,
        window_size_left=47,
        seq_q_lens=seq_q_lens,
        seq_kv_lens=seq_kv_lens,
    )
    expected = _ref_sdpa_full(
        q,
        k,
        v,
        scale=scale,
        is_causal=True,
        causal_bottom_right=True,
        window_size_left=47,
        seq_q_lens=seq_q_lens,
        seq_kv_lens=seq_kv_lens,
    )
    torch.testing.assert_close(result.float(), expected, atol=0.1, rtol=5e-2)


@pytest.mark.L0
@torch_fork_set_rng(seed=10)
def test_dsl_sm120_long_sequence_multi_wave():
    """Launch far beyond one wave: ceil(4096/128) * B * H = 512 CTAs against
    ~170 SMs, causal so per-CTA work varies across the grid."""

    _run_case(batch=2, h_q=8, h_kv=8, s_q=4096, s_kv=4096, head_dim=128, is_causal=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=11)
def test_dsl_sm120_fully_masked_rows():
    """Rows with no visible keys must write O := 0, never NaN.

    A zero-length KV batch is the one graph-reachable fully-masked shape:
    native graph validation rejects the mask-geometry routes (bottom-right
    causal or SWA with S_q > S_kv) before any engine runs. The kernel side
    still covers the interesting edge — zero KV iterations for the whole
    batch, with the epilogue required to write zeros.
    """

    seq_q_lens = torch.tensor([128, 128], dtype=torch.int32, device="cuda")
    seq_kv_lens = torch.tensor([0, 96], dtype=torch.int32, device="cuda")
    _run_case(batch=2, s_q=128, s_kv=128, head_dim=64, seq_q_lens=seq_q_lens, seq_kv_lens=seq_kv_lens)


@pytest.mark.L0
@pytest.mark.parametrize(
    "mask_kwargs",
    [
        {},
        {"is_causal": True},
        {"is_causal": True, "causal_bottom_right": True},
        {"is_causal": True, "window_size_left": 31},
    ],
    ids=["dense", "causal", "causal_br", "causal_swa"],
)
@pytest.mark.parametrize("stats_use_log2", [False, True], ids=["ln", "log2"])
@torch_fork_set_rng(seed=13)
def test_dsl_sm120_stats(mask_kwargs, stats_use_log2):
    """generate_stats=True: the Stats output matches the LSE in the requested base."""

    _run_case(batch=2, h_q=4, h_kv=2, s_q=256, s_kv=256, head_dim=128, check_stats=True, stats_use_log2=stats_use_log2, **mask_kwargs)


@pytest.mark.L0
@torch_fork_set_rng(seed=59)
def test_dsl_sm120_strided_stats():
    """Dense LSE is written directly through a permuted, gapped layout."""

    _require_dsl()
    batch, h_q, h_kv, sequence, head_dim = 2, 4, 2, 128, 128
    scale = 1.0 / math.sqrt(head_dim)
    q = _bhsd(batch, h_q, sequence, head_dim, torch.float16)
    k = _bhsd(batch, h_kv, sequence, head_dim, torch.float16)
    v = _bhsd(batch, h_kv, sequence, head_dim, torch.float16)
    _, contiguous_stats = _run_dsl_graph(q, k, v, scale=scale, is_causal=True, return_stats=True)
    output, strided_stats = _run_dsl_graph(q, k, v, scale=scale, is_causal=True, return_stats=True, stats_layout="strided")
    expected, expected_stats = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, return_stats=True)
    torch.testing.assert_close(strided_stats, contiguous_stats, atol=0, rtol=0)
    torch.testing.assert_close(strided_stats.squeeze(-1), expected_stats, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(output.float(), expected, atol=0.1, rtol=5e-2)


@pytest.mark.L0
@torch_fork_set_rng(seed=14)
def test_dsl_sm120_stats_padded_trim():
    """Rows past seq_len_q[b] and rows with no visible key produce LSE = -inf.

    Batch 0 pairs a short Q length with a zero-length KV segment, so its
    valid rows are -inf via the dead-row path and its tail rows via the
    per-batch trim; batch 1 keeps finite LSE up to its Q length.
    """

    seq_q_lens = torch.tensor([96, 128], dtype=torch.int32, device="cuda")
    seq_kv_lens = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
    _run_case(
        batch=2,
        s_q=128,
        s_kv=128,
        head_dim=64,
        seq_q_lens=seq_q_lens,
        seq_kv_lens=seq_kv_lens,
        check_stats=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=18)
def test_dsl_sm120_sink():
    """Causal + attention sink: per-Q-head logit in the softmax denominator."""

    _run_case(batch=2, h_q=8, h_kv=2, s_q=256, s_kv=256, head_dim=64, is_causal=True, with_sink=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=19)
def test_dsl_sm120_sink_stats():
    """The sink enters the LSE: Stats must match the sink-extended logsumexp."""

    _run_case(batch=2, h_q=4, h_kv=4, s_q=256, s_kv=256, head_dim=128, is_causal=True, with_sink=True, check_stats=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=20)
def test_dsl_sm120_sink_dead_rows():
    """With a sink, rows with no visible key keep a finite LSE (the sink
    alone) and O := 0; rows past seq_len_q[b] still trim to -inf."""

    seq_q_lens = torch.tensor([96, 128], dtype=torch.int32, device="cuda")
    seq_kv_lens = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
    _run_case(
        batch=2,
        s_q=128,
        s_kv=128,
        head_dim=64,
        seq_q_lens=seq_q_lens,
        seq_kv_lens=seq_kv_lens,
        with_sink=True,
        check_stats=True,
    )


@pytest.mark.L1
@torch_fork_set_rng(seed=21)
def test_dsl_sm120_sink_variants():
    """Sink across bf16 + MQA, 64-wide tiles, and the direct wrapper."""

    _run_case(h_q=8, h_kv=1, s_q=256, s_kv=256, head_dim=128, dtype=torch.bfloat16, is_causal=True, with_sink=True)
    _run_case(q_tile=64, kv_tile=64, s_q=128, s_kv=128, head_dim=64, with_sink=True, check_stats=True)

    _require_dsl()
    from cudnn.sdpa.fwd import sdpa_fwd_wrapper_dsl_sm120

    q = _bhsd(2, 4, 128, 128, torch.float16)
    k = _bhsd(2, 4, 128, 128, torch.float16)
    v = _bhsd(2, 4, 128, 128, torch.float16)
    sinks = torch.randn(1, 4, 1, 1, dtype=torch.float32, device="cuda")
    scale = 1.0 / math.sqrt(128)
    o_tensor, lse_tensor = sdpa_fwd_wrapper_dsl_sm120(q, k, v, is_causal=True, sinks=sinks)
    expected_o, expected_lse = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, sinks=sinks, return_stats=True)
    torch.testing.assert_close(o_tensor.float(), expected_o, atol=0.1, rtol=5e-2)
    torch.testing.assert_close(lse_tensor, expected_lse, atol=2e-2, rtol=2e-2)


@pytest.mark.L1
@torch_fork_set_rng(seed=15)
def test_dsl_sm120_stats_variants():
    """LSE across bf16 + GQA, 64-wide tiles, large D, and multi-wave grids."""

    _run_case(h_q=8, h_kv=1, s_q=256, s_kv=256, head_dim=128, dtype=torch.bfloat16, is_causal=True, check_stats=True)
    _run_case(q_tile=64, kv_tile=64, s_q=128, s_kv=128, head_dim=64, check_stats=True)
    _run_case(head_dim=256, s_q=128, s_kv=128, check_stats=True)  # d256 flavor: default (64, 64)
    _run_case(batch=2, h_q=8, s_q=4096, s_kv=4096, head_dim=128, is_causal=True, check_stats=True)


@pytest.mark.L1
@torch_fork_set_rng(seed=16)
def test_dsl_sm120_wrapper_lse():
    """The direct wrapper returns the (B, H, Sq) natural-log LSE."""

    _require_dsl()
    from cudnn.sdpa.fwd import sdpa_fwd_wrapper_dsl_sm120

    q = _bhsd(2, 4, 128, 128, torch.float16)
    k = _bhsd(2, 4, 128, 128, torch.float16)
    v = _bhsd(2, 4, 128, 128, torch.float16)
    scale = 1.0 / math.sqrt(128)
    o_tensor, lse_tensor = sdpa_fwd_wrapper_dsl_sm120(q, k, v, is_causal=True)
    expected_o, expected_lse = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, return_stats=True)
    torch.testing.assert_close(o_tensor.float(), expected_o, atol=0.1, rtol=5e-2)
    torch.testing.assert_close(lse_tensor, expected_lse, atol=2e-2, rtol=2e-2)


@pytest.mark.L0
@torch_fork_set_rng(seed=17)
def test_dsl_sm120_execute_contract_mismatches():
    """execute() rejects lse/sinks that contradict the compiled specialization.

    The kernel specializes on sink and LSE presence at compile time, so a
    mismatch at execute is a hard error: substituting a zeros sink would
    silently change the softmax denominator, and a provided-but-uncompiled
    LSE would be silently left unwritten.
    """

    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    q = _bhsd(1, 4, 128, 128, torch.float16)
    k = _bhsd(1, 4, 128, 128, torch.float16)
    v = _bhsd(1, 4, 128, 128, torch.float16)
    o = torch.empty_like(q)
    lse = torch.empty(1, 4, 128, dtype=torch.float32, device="cuda")
    sinks = torch.randn(1, 4, 1, 1, dtype=torch.float32, device="cuda")

    # Compiled WITH sink + LSE: both must be provided at execute.
    api = SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse, has_sink=True)
    assert api.check_support()
    api.compile()
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="sinks is required"):
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, lse_tensor=lse)
    with pytest.raises(ValueError, match="lse_tensor is required"):
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, sinks=sinks)
    # Sinks are consumed as fp32 directly — no implicit cast (which would
    # allocate and launch a kernel on the execute hot path).
    with pytest.raises(ValueError, match="sinks must be float32"):
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, lse_tensor=lse, sinks=sinks.to(torch.bfloat16))

    # Compiled WITHOUT sink or LSE: providing either is rejected, and the
    # matching call runs with no LSE buffer anywhere (store compiled out).
    api = SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o)
    assert api.check_support()
    api.compile()
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="without sink support"):
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, sinks=sinks)
    with pytest.raises(ValueError, match="without an LSE output"):
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, lse_tensor=lse)
    # Same contract for per-batch lengths: a specialization compiled without
    # them must not silently ignore a provided tensor (nor, the other way,
    # substitute a zeros dummy that would mask every row).
    seq_kv = torch.full((1,), 128, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="without per-batch KV lengths"):
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_kv_lens=seq_kv)
    with pytest.raises(ValueError, match="without per-batch Q lengths"):
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=seq_kv)
    api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o)
    torch.cuda.synchronize()
    expected = _ref_sdpa_full(q, k, v, scale=1.0 / math.sqrt(128))
    torch.testing.assert_close(o.float(), expected, atol=0.1, rtol=5e-2)

    # THD LSE must be declared packed: token-major [t, h] or head-major
    # [h, t]. A dense-contiguous declaration (stride (S*H, S, 1)) is valid
    # head-major (head_stride S); a padded sequence stride matches NEITHER layout
    # and is rejected up front instead of being silently mis-addressed.
    lse_padded = torch.empty(4 * 128 * 2, dtype=torch.float32, device="cuda").as_strided((1, 4, 128), (4 * 128 * 2, 128 * 2, 2))
    with pytest.raises(ValueError, match="token-major"):
        SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse_padded, thd=True).check_support()
    api = SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse, thd=True)
    assert api.check_support() and api.thd_stats_head_major and api.thd_stats_head_stride == 128

    # THD execute keeps the same presence contract as dense: the raise fires
    # before any packing or launch, so plain dense buffers suffice here.
    lse_thd = torch.empty(1 * 4 * 128, dtype=torch.float32, device="cuda").as_strided((1, 4, 128), (128 * 4, 1, 4))
    api = SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse_thd, thd=True)
    assert api.check_support()
    api.compile()
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="lse_tensor is required"):
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=seq_kv, seq_kv_lens=seq_kv)
    api = SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True)
    assert api.check_support()
    api.compile()
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="without an LSE output"):
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=seq_kv, seq_kv_lens=seq_kv, lse_tensor=lse_thd)

    # Right-band contract (band model): window_size_right is the causal
    # diagonal's right bound (0 = plain causal) and therefore requires
    # is_causal; negative bounds are rejected.
    with pytest.raises(ValueError, match="requires is_causal"):
        SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, window_size_right=8).check_support()
    with pytest.raises(ValueError, match="window_size_right must be >= 0"):
        SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, is_causal=True, window_size_right=-1).check_support()


@pytest.mark.L0
@torch_fork_set_rng(seed=22)
def test_dsl_sm120_thd():
    """THD self-attention: packed ragged batch vs per-sequence references."""

    _run_thd_case(seq_q_lens=[200, 150], seq_kv_lens=[200, 150], is_causal=True)


@pytest.mark.L0
@pytest.mark.parametrize("d_qk,d_v", [(64, 64), (128, 128), (192, 128), (248, 248), (512, 512)], ids=["d64", "d128", "d192x128", "d248", "d512"])
@torch_fork_set_rng(seed=23)
def test_dsl_sm120_thd_nan_capacity_tail(d_qk, d_v):
    """THD with a NaN-poisoned capacity tail: O must be finite and correct.
    (248, 248) runs the d256 kernel with zero-filled pad columns in the tail;
    (512, 512) the d512 kernel (two warps per Q slab sanitize the V tail)."""

    _run_thd_case(seq_q_lens=[200, 150, 47], seq_kv_lens=[200, 150, 47], head_dim=d_qk, head_dim_v=d_v, is_causal=True, nan_capacity_tail=True)


@pytest.mark.L0
@pytest.mark.parametrize("head_dim", [128, 256, 512], ids=["d128", "d256", "d512"])
@torch_fork_set_rng(seed=27)
def test_dsl_sm120_thd_multi_unit_per_cta(head_dim: int):
    """THD with more live units than the machine has CTAs.

    The other THD cases are small enough that every CTA is handed at most one
    unit, so they never exercise re-entering the K/V pipeline for a second one
    -- the regime where an unmatched consumer arrival on bar_k/v_consumed used
    to desynchronise the next unit's producer handshake. These lengths give
    O(100) units against a grid sized to the SM count, so CTAs claim repeatedly,
    and each unit spans several K/V tiles.
    """

    _run_thd_case(
        seq_q_lens=[1024, 768, 512, 256],
        seq_kv_lens=[1024, 768, 512, 256],
        h_q=8,
        h_kv=2,
        head_dim=head_dim,
        is_causal=True,
        check_stats=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=23)
def test_dsl_sm120_thd_cross():
    """THD cross-attention: unequal packed Q and KV token totals."""

    _run_thd_case(seq_q_lens=[200, 150], seq_kv_lens=[180, 120], is_causal=True, head_dim=128)


@pytest.mark.L0
@torch_fork_set_rng(seed=24)
def test_dsl_sm120_thd_bottom_right():
    """THD + bottom-right causal: per-sequence diagonals"""

    _run_thd_case(seq_q_lens=[100, 60], seq_kv_lens=[180, 120], is_causal=True, causal_bottom_right=True)


@pytest.mark.L0
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@torch_fork_set_rng(seed=30)
def test_dsl_sm120_thd_stats(stats_layout: str):
    """THD + generate_stats: the ragged Stats output is written in the
    caller's declared layout — token-major [t, h] or head-major [h, t]."""

    _run_thd_case(seq_q_lens=[200, 150], seq_kv_lens=[200, 150], is_causal=True, check_stats=True, stats_layout=stats_layout)


@pytest.mark.L1
@torch_fork_set_rng(seed=32)
def test_dsl_sm120_thd_swa_stats():
    """THD + causal left sliding window + ragged Stats: the window trims the
    per-sequence LSE denominator, and a distinct compiled specialization
    (window_size_left is a template parameter) carries the token-major store."""

    _run_thd_case(seq_q_lens=[150, 90], seq_kv_lens=[150, 90], is_causal=True, window_size_left=32, check_stats=True)


@pytest.mark.L1
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@torch_fork_set_rng(seed=25)
def test_dsl_sm120_thd_gqa_sink(stats_layout: str):
    """THD + GQA + attention sink through the packed epilogue fold, with the
    sink entering the ragged Stats (both declared layouts)."""

    _run_thd_case(seq_q_lens=[130, 70], seq_kv_lens=[130, 70], h_q=8, h_kv=2, is_causal=True, with_sink=True, check_stats=True, stats_layout=stats_layout)


@pytest.mark.L1
@pytest.mark.parametrize("head_dim", [64, 256, 512], ids=["d64", "d256", "d512"])
@torch_fork_set_rng(seed=26)
def test_dsl_sm120_thd_zero_length_sequence(head_dim: int):
    """A zero-length sequence contributes no tokens and must not perturb its
    packed neighbors (O and ragged Stats). The last sequence has Q tokens but
    ZERO keys inside a live launch: its rows must come back O := 0 with
    LSE := -inf through the kernel's row_sum <= 0 guard, not stale memory."""

    _run_thd_case(seq_q_lens=[128, 0, 64], seq_kv_lens=[100, 0, 0], head_dim=head_dim, is_causal=True, check_stats=True)


@pytest.mark.L1
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@pytest.mark.parametrize("with_sink", [False, True], ids=["no_sink", "sink"])
@torch_fork_set_rng(seed=31)
def test_dsl_sm120_thd_all_kv_zero_stats(with_sink: bool, stats_layout: str):
    """Every KV length zero: the launch goes through the KERNEL's dead-row
    path (O := 0, LSE := -inf, or the sink value alone — the sink column
    keeps the softmax denominator alive) with the packed KV extent clamped
    to one never-dereferenced token (a zero-token K/V view cannot back a
    CuTe layout) — no adapter-side fills, in either declared layout."""

    _run_thd_case(seq_q_lens=[64, 32], seq_kv_lens=[0, 0], with_sink=with_sink, check_stats=True, stats_layout=stats_layout)


@pytest.mark.L1
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@torch_fork_set_rng(seed=34)
def test_dsl_sm120_thd_all_q_zero_stats(stats_layout: str):
    """Every Q length zero (t_q == 0): no query token exists anywhere, so the
    packed O/Stats have zero rows and execute must be a complete NO-OP — the
    sentinel-filled buffers come back untouched, with live KV and with the
    fully-degenerate all-zero KV as well."""

    _run_thd_case(seq_q_lens=[0, 0], seq_kv_lens=[50, 30], check_stats=True, stats_layout=stats_layout)
    _run_thd_case(seq_q_lens=[0, 0], seq_kv_lens=[0, 0], check_stats=True, stats_layout=stats_layout)


@pytest.mark.L0
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@torch_fork_set_rng(seed=35)
def test_dsl_sm120_thd_cu_seq_len_stats(stats_layout: str):
    """THD with the cu_seq_len_q/kv length form ((B+1,) prefix sums, cuDNN
    9.24+ — the form TE/PyT/vLLM natively hold): the lowering derives the
    per-batch lengths host-side from the same inherent tolist round-trip, so
    results are identical to the seq_len form, ragged Stats included."""

    _run_thd_case(seq_q_lens=[200, 150], seq_kv_lens=[200, 150], is_causal=True, check_stats=True, stats_layout=stats_layout, cu_lens=True)


@pytest.mark.L1
@torch_fork_set_rng(seed=36)
def test_dsl_sm120_thd_cu_seq_len_zero_lens():
    """cu_seq_len form with degenerate lengths: a zero-length sequence
    (repeated prefix value), an all-zero KV side (kernel dead-row path), and
    the all-zero Q no-op keep the same semantics as the seq_len form."""

    _run_thd_case(seq_q_lens=[128, 0, 64], seq_kv_lens=[100, 0, 0], is_causal=True, check_stats=True, cu_lens=True)
    _run_thd_case(seq_q_lens=[64, 32], seq_kv_lens=[0, 0], check_stats=True, cu_lens=True)
    _run_thd_case(seq_q_lens=[0, 0], seq_kv_lens=[50, 30], check_stats=True, cu_lens=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=37)
def test_dsl_sm120_thd_compile_key_plan_time_only(monkeypatch):
    """Issue #552: the THD compile key carries NO packed totals.

    ``compile()`` builds the one artifact at plan time (the token extents
    compile dynamic, ``max_sq`` is a runtime launch argument), and executes
    with DIFFERENT packed totals re-bind it — zero ``cute.compile`` calls on
    the execute path. Keying the compile on the totals degenerated into a
    fresh multi-second compile per step under continuous batching (the
    totals change every step), and correctness is checked per total to prove
    one artifact serves them all.
    """
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    b, h, s, d = 2, 4, 256, 128
    dtype = torch.float16
    scale = 1.0 / math.sqrt(d)
    q, k, v = (_bhsd(b, h, s, d, dtype) for _ in range(3))
    o = torch.zeros_like(q)
    api = SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True)
    assert api.check_support()
    api.compile()
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")
    # Plan-time compile: no deferred sentinel, the artifact already exists.
    assert api._compiled_kernel != "thd-deferred"
    info_plan = api._k_mod.compile.cache_info()
    compile_entry = api._k_mod.compile
    monkeypatch.setattr(api._k_mod, "compile", lambda *a, **k: pytest.fail("execute must not look up the compile cache"))

    def _run_and_check(seq_lens):
        lens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens)
        torch.cuda.synchronize()
        base_q = q.transpose(1, 2).reshape(b * s, h, d)
        base_k = k.transpose(1, 2).reshape(b * s, h, d)
        base_v = v.transpose(1, 2).reshape(b * s, h, d)
        base_o = o.transpose(1, 2).reshape(b * s, h, d)
        off = 0
        for length in seq_lens:
            qs = base_q[off : off + length].float()
            ks = base_k[off : off + length].float()
            vs = base_v[off : off + length].float()
            scores = torch.einsum("lhd,mhd->hlm", qs, ks) * scale
            ref = torch.einsum("hlm,mhd->lhd", torch.softmax(scores, dim=-1), vs)
            torch.testing.assert_close(base_o[off : off + length].float(), ref, atol=5e-2, rtol=3e-2)
            off += length

    _run_and_check([200, 150])
    _run_and_check([64, 33])
    info_exec = compile_entry.cache_info()
    assert info_exec.misses == info_plan.misses, "a THD execute minted a new kernel compile (runtime data leaked into the compile key)"
    assert info_exec == info_plan


@pytest.mark.L0
@torch_fork_set_rng(seed=45)
def test_dsl_sm120_thd_lens_never_reach_host():
    """Issue #552 (D2H removal): the length tensors are consumed ONLY on
    device — the setup kernel builds the metadata, the ragged views bind
    buffer capacities, and the grid is the plan-time declared-S_q envelope
    (tiles past a sequence's real length drain without loads or stores).
    The old host round-trip helper (_thd_host_lens) is GONE from the
    adapter entirely, while full numerics run in both length forms."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDsl, SdpaFwdDslSm120

    assert not hasattr(SdpaFwdDsl, "_thd_host_lens") and not hasattr(SdpaFwdDslSm120, "_thd_host_lens")
    _run_thd_case(seq_q_lens=[200, 150], seq_kv_lens=[180, 120], is_causal=True, check_stats=True, stats_layout="token_major")
    _run_thd_case(seq_q_lens=[200, 150], seq_kv_lens=[180, 120], is_causal=True, check_stats=True, stats_layout="head_major", cu_lens=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=46)
def test_dsl_sm120_thd_execute_never_syncs():
    """Issue #552 endgame (SM120): the THD execute performs NO synchronizing
    CUDA call — no length D2H, no pageable H2D, no device/stream sync —
    pinned by torch's sync debug mode ("error"), which raises on any;
    results are bitwise identical to an unguarded execute."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    b, h, s, d = 2, 4, 256, 128
    dtype = torch.float16
    q, k, v = (_bhsd(b, h, s, d, dtype) for _ in range(3))
    o = torch.zeros_like(q)
    api = SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True)
    assert api.check_support()
    api.compile()
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")
    lens = torch.tensor([200, 150], dtype=torch.int32, device="cuda")

    # Warm-up outside the guarded region: allocator pools and lazy launcher
    # state populate here, so the guarded execute reuses cached blocks.
    api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens)
    torch.cuda.synchronize()
    o_ref = o.clone()
    o.zero_()
    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode(2)
    try:
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens)
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync_mode)
    torch.cuda.synchronize()
    assert torch.equal(o, o_ref)


@pytest.mark.L0
@torch_fork_set_rng(seed=47)
def test_dsl_sm120_thd_execute_cuda_graph_capture():
    """Issue #552 endgame (SM120): THD execute is CUDA-GRAPH CAPTURABLE — no
    D2H, no pageable H2D, plan-time envelope grid. Capture once, then
    replay with DIFFERENT lengths written into the same device tensors: the
    replay must honor them (per-sequence lengths are read on device by the
    setup and main kernels), proving no host value was baked into the
    graph."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    b, h, s, d = 2, 4, 256, 128
    dtype = torch.float16
    scale = 1.0 / math.sqrt(d)
    q, k, v = (_bhsd(b, h, s, d, dtype) for _ in range(3))
    o = torch.zeros_like(q)
    api = SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True)
    assert api.check_support()
    api.compile()
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")
    lens = torch.tensor([200, 150], dtype=torch.int32, device="cuda")

    def _check(seq_lens):
        base_q = q.transpose(1, 2).reshape(b * s, h, d)
        base_k = k.transpose(1, 2).reshape(b * s, h, d)
        base_v = v.transpose(1, 2).reshape(b * s, h, d)
        base_o = o.transpose(1, 2).reshape(b * s, h, d)
        off = 0
        for length in seq_lens:
            qs = base_q[off : off + length].float()
            ks = base_k[off : off + length].float()
            vs = base_v[off : off + length].float()
            scores = torch.einsum("lhd,mhd->hlm", qs, ks) * scale
            ref = torch.einsum("hlm,mhd->lhd", torch.softmax(scores, dim=-1), vs)
            torch.testing.assert_close(base_o[off : off + length].float(), ref, atol=5e-2, rtol=3e-2)
            off += length

    api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens)
        # Clobber O before each replay: the warm-up (and nothing else) has already
        # produced the [200, 150] answer, so without this the first assertion
        # would be satisfied by stale warm-up output even if replay did nothing.
        o.zero_()
        graph.replay()
        torch.cuda.synchronize()
        _check([200, 150])
        # New lengths into the SAME device tensor — replay must honor them.
        lens.copy_(torch.tensor([64, 33], dtype=torch.int32, device="cuda"))
        o.zero_()
        graph.replay()
        torch.cuda.synchronize()
        _check([64, 33])
    finally:
        graph.reset()


@pytest.mark.L1
@torch_fork_set_rng(seed=48)
def test_dsl_sm120_thd_cu_nonzero_base_normalized():
    """The device-side metadata build NORMALIZES cu prefix sums (subtracts
    element 0): the packed buffers are addressed from token 0, so a cu
    tensor sliced from a larger prefix (cu[0] != 0) means the same lengths
    and must produce bitwise-identical results."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    b, h, s, d = 2, 4, 256, 128
    dtype = torch.float16
    q, k, v = (_bhsd(b, h, s, d, dtype) for _ in range(3))
    o = torch.zeros_like(q)
    api = SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True, cu_seq_q_lens=True, cu_seq_kv_lens=True)
    assert api.check_support()
    api.compile()
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")

    def _run(base_q, base_kv):
        # Distinct Q/KV prefix tensors with DIFFERENT lengths and bases: a
        # normalization that subtracts one side's base from the other (or
        # shares one tensor for both) cannot pass this by accident.
        cu_q = torch.tensor([base_q, base_q + 200, base_q + 350], dtype=torch.int32, device="cuda")
        cu_kv = torch.tensor([base_kv, base_kv + 180, base_kv + 310], dtype=torch.int32, device="cuda")
        o.zero_()
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=cu_q, seq_kv_lens=cu_kv)
        torch.cuda.synchronize()
        return o.clone()

    assert torch.equal(_run(0, 0), _run(1000, 7000))


@pytest.mark.L0
@torch_fork_set_rng(seed=9)
def test_dsl_sm120_dense_flex_bhsd_contiguous():
    """BHSD-contiguous Q/K/V/O (dense_flex): served via compact-BSHD normalization."""

    batch, h_q, h_kv, s, head_dim = 2, 8, 2, 256, 64
    scale = 1.0 / math.sqrt(head_dim)
    q = torch.randn(batch, h_q, s, head_dim, device="cuda", dtype=torch.float16)
    k = torch.randn(batch, h_kv, s, head_dim, device="cuda", dtype=torch.float16)
    v = torch.randn(batch, h_kv, s, head_dim, device="cuda", dtype=torch.float16)
    output = torch.empty_like(q)

    result = _run_dsl_graph(q, k, v, scale=scale, o_gpu=output, is_causal=True)
    expected = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True)
    torch.testing.assert_close(result.float(), expected, atol=0.1, rtol=5e-2)


@pytest.mark.L0
@pytest.mark.parametrize(
    ("head_dim", "kv_tile"),
    [
        (16, None),
        (112, None),
        (160, None),
        (192, None),
        (208, None),
        (224, None),
        (240, None),
        (248, None),  # d256 template, zero-padded 248 -> 256
        (256, None),
        (256, 64),
        (504, None),  # d512 template, zero-padded 504 -> 512
        (512, None),
    ],
)
@torch_fork_set_rng(seed=2)
def test_dsl_sm120_representative_head_dimensions(head_dim: int, kv_tile: int | None):
    _run_case(head_dim=head_dim, kv_tile=kv_tile)


@pytest.mark.L0
@torch_fork_set_rng(seed=2)
def test_dsl_sm120_flavor_routing():
    """The adapter resolves the kernel flavor from the head dims: dims the
    general template would tile at 256 on both sides (f16: above 240) run the
    d256 template, dimensions independently in (256, 512] the d512
    template, everything else the general one.
    Unset tile knobs resolve exactly as on the general template; explicit knobs are honored
    on both templates (a geometry that does not fit SMEM declines, as on the
    general template). The d512 template has one CTA tile, (64, 32), and its
    kv_tile 32 exists for no other head dim."""

    _require_dsl()
    from cudnn.sdpa.fwd import sdpa_fwd_wrapper_dsl_sm120
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    def _api(d_qk, d_v, **kw):
        q = _bhsd(1, 4, 128, d_qk, torch.float16)
        k = _bhsd(1, 4, 128, d_qk, torch.float16)
        v = _bhsd(1, 4, 128, d_v, torch.float16)
        o = _bhsd(1, 4, 128, d_v, torch.float16)
        return SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, **kw)

    for d_qk, d_v in ((64, 64), (128, 128), (192, 128), (256, 128), (240, 240), (256, 240)):
        api = _api(d_qk, d_v)
        assert api.check_support() and api.flavor is None, (d_qk, d_v)  # general template
    ref = _api(240, 240)  # general template at the same grid: the flavor must not change the tiles
    assert ref.check_support() and ref.flavor is None
    for d_qk, d_v in ((256, 256), (248, 248), (256, 248)):
        api = _api(d_qk, d_v)
        assert api.check_support() and api.flavor == (256, 256) and (api.q_tile, api.kv_tile) == (ref.q_tile, ref.kv_tile), (d_qk, d_v)
    api = _api(256, 256, tile_m=128)
    assert api.check_support() and (api.q_tile, api.kv_tile) == (128, 64)  # explicit knob honored, default for the rest
    with pytest.raises(NotImplementedError, match="shared memory"):
        _api(256, 256, tile_n=128).check_support()  # a 128-wide KV tile does not fit at d256 in half precision
    for d_qk, d_v in ((264, 264), (264, 512), (512, 264), (272, 320), (384, 448), (496, 496), (512, 512), (504, 504), (512, 504)):
        api = _api(d_qk, d_v)
        assert api.check_support() and api.flavor == (512, 512) and (api.q_tile, api.kv_tile) == (64, 32), (d_qk, d_v)
    api = _api(512, 512, tile_m=64, tile_n=32)
    assert api.check_support() and (api.q_tile, api.kv_tile) == (64, 32)  # the one explicit tile the flavor takes
    with pytest.raises(NotImplementedError, match="shared memory"):
        _api(512, 512, tile_n=64).check_support()  # a 64-row K plus V tile is 128 KiB at d512
    with pytest.raises(NotImplementedError, match="shared memory"):
        _api(512, 512, tile_m=128).check_support()  # the 128 x 512 O staging tile alone is 128 KiB
    with pytest.raises(NotImplementedError, match="no kernel"):
        _api(128, 128, tile_n=32).check_support()  # kv_tile 32 is the d512 flavor's alone
    for d_qk, d_v in ((256, 512), (512, 256), (248, 264), (264, 248), (584, 512), (512, 520)):
        with pytest.raises(ValueError, match="head dimensions must fit a supported wide flavor"):
            _api(d_qk, d_v).check_support()
    # The general template still takes the knobs.
    api = _api(128, 128, tile_m=64, tile_n=64)
    assert api.check_support() and (api.q_tile, api.kv_tile) == (64, 64)
    q = _bhsd(1, 4, 128, 256, torch.float16)
    with pytest.raises(NotImplementedError, match="shared memory"):
        sdpa_fwd_wrapper_dsl_sm120(q, q, q, q_tile=128, kv_tile=128)


@pytest.mark.L0
def test_dsl_sm120_d512_template_rejects_dims_and_tiles_outside_its_table():
    """The d512 template's compile() refuses head dims the adapter would never
    route to it, and its kernel refuses any CTA tile but (64, 32) — routing
    bugs, not user errors, so they raise."""

    _require_dsl()
    from cudnn.sdpa.fwd import api_dsl
    from cudnn.sdpa.fwd.config_sm120 import D512_FLAVOR, TemplateParams

    cc = torch.cuda.get_device_capability()
    module = api_dsl._load_sm120_kernel_module(D512_FLAVOR, TemplateParams(q_tile=64, kv_tile=32))
    for d_qk, d_v in ((256, 256), (256, 512), (512, 256), (584, 512), (512, 520)):
        with pytest.raises(ValueError, match="head dim"):
            module.compile(compute_capability=cc, b=1, qh=1, kh=1, sq=128, skv=128, d_qk=d_qk, d_v=d_v, has_lse=False)
    module = api_dsl._load_sm120_kernel_module(D512_FLAVOR, TemplateParams(q_tile=64, kv_tile=64))
    with pytest.raises(ValueError, match=r"\(q_tile, kv_tile\) must be"):
        module.compile(compute_capability=cc, b=1, qh=1, kh=1, sq=128, skv=128, d_qk=512, d_v=512, has_lse=False)


@pytest.mark.L0
def test_dsl_sm120_d256_template_rejects_dims_outside_its_envelope():
    """The d256 template's compile() refuses head dims the adapter would never
    route to it — a routing bug, not a user error, so it raises."""

    _require_dsl()
    from cudnn.sdpa.fwd import api_dsl
    from cudnn.sdpa.fwd.config_sm120 import D256_FLAVOR, TemplateParams

    module = api_dsl._load_sm120_kernel_module(D256_FLAVOR, TemplateParams(q_tile=64, kv_tile=64))
    with pytest.raises(ValueError, match="do not tile to"):
        module.compile(compute_capability=torch.cuda.get_device_capability(), b=1, qh=1, kh=1, sq=128, skv=128, d_qk=240, d_v=240, has_lse=False)


@pytest.mark.L0
@pytest.mark.parametrize(
    ("head_dim", "head_dim_v"),
    [(192, 128), (128, 192), (96, 32), (128, 48)],
    ids=["mla192x128", "v_wider", "small_mixed", "cross_swizzle"],
)
@torch_fork_set_rng(seed=23)
def test_dsl_sm120_mixed_head_dims(head_dim: int, head_dim_v: int):
    """D_QK != D_V: independent QK^T contraction and P@V output widths.

    (192, 128) is the MLA-style shape; the K and V SMEM tiles and TMA swizzle
    configurations differ, so a reversed pair and a small mixed pair guard the
    per-tensor address math in both directions, and (128, 48) pins K and V on
    DIFFERENT swizzle modes (s128b vs s32b)."""
    _run_case(batch=2, h_q=4, h_kv=4, s_q=256, s_kv=384, head_dim=head_dim, head_dim_v=head_dim_v)


@pytest.mark.L0
@torch_fork_set_rng(seed=24)
def test_dsl_sm120_mixed_head_dims_causal_gqa_stats():
    """MLA shape under bottom-right causal + GQA, with the LSE checked (the
    stats path depends only on D_QK; this pins that it survives the split)."""
    _run_case(
        batch=2,
        h_q=8,
        h_kv=2,
        s_q=192,
        s_kv=320,
        head_dim=192,
        head_dim_v=128,
        is_causal=True,
        causal_bottom_right=True,
        check_stats=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=25)
def test_dsl_sm120_thd_mixed_head_dims():
    """THD packed views carry per-tensor head dims (Q/K at 192, V/O at 128),
    with the ragged Stats checked under the bottom-right diagonal."""
    _run_thd_case(
        seq_q_lens=[33, 128, 7],
        seq_kv_lens=[65, 128, 190],
        h_q=4,
        h_kv=2,
        head_dim=192,
        head_dim_v=128,
        is_causal=True,
        causal_bottom_right=True,
        check_stats=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=26)
def test_dsl_sm120_mixed_head_dims_masks():
    """MLA shape under the remaining mask family: top-left causal, and causal
    with a left sliding window (the mask math lives on the QK^T side, so this
    pins that it stays anchored to D_QK after the split)."""
    _run_case(batch=2, h_q=4, h_kv=4, s_q=256, s_kv=256, head_dim=192, head_dim_v=128, is_causal=True)
    _run_case(batch=2, h_q=4, h_kv=4, s_q=256, s_kv=256, head_dim=192, head_dim_v=128, is_causal=True, window_size_left=96)


@pytest.mark.L0
@torch_fork_set_rng(seed=27)
def test_dsl_sm120_mixed_head_dims_padded_stats():
    """MLA shape + per-batch Q/KV lengths with the LSE checked: rows past
    seq_len_q[b] zero-fill O through the epilogue's D_V-guarded store and trim
    the LSE to -inf, so the changed store guard and the stats trim are
    exercised together."""
    seq_q_lens = torch.tensor([230, 120], dtype=torch.int32, device="cuda")
    seq_kv_lens = torch.tensor([180, 240], dtype=torch.int32, device="cuda")
    _run_case(
        batch=2,
        h_q=4,
        h_kv=4,
        s_q=256,
        s_kv=256,
        head_dim=192,
        head_dim_v=128,
        seq_q_lens=seq_q_lens,
        seq_kv_lens=seq_kv_lens,
        check_stats=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=28)
def test_dsl_sm120_mixed_head_dims_sink_bf16():
    """MLA shape + attention sink with the LSE checked (the sink logit rides
    the softmax denominator, which depends only on D_QK), on bf16 to cover the
    second dtype."""
    _run_case(
        batch=2,
        h_q=8,
        h_kv=2,
        s_q=256,
        s_kv=256,
        head_dim=192,
        head_dim_v=128,
        dtype=torch.bfloat16,
        is_causal=True,
        with_sink=True,
        check_stats=True,
    )


@pytest.mark.L0
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@torch_fork_set_rng(seed=29)
def test_dsl_sm120_thd_mixed_head_dims_sink(stats_layout: str):
    """THD + mixed head dims + sink + ragged Stats: the packed per-tensor D
    views and the sink denominator together, without a mask (the THD
    mixed-dim causal case is covered above). The Stats ragged offsets derive
    from Q's (d_qk-based) offsets, so both declared LSE layouts are pinned
    under d_qk != d_v."""
    _run_thd_case(
        seq_q_lens=[130, 70, 9],
        seq_kv_lens=[130, 70, 190],
        h_q=8,
        h_kv=2,
        head_dim=192,
        head_dim_v=128,
        with_sink=True,
        check_stats=True,
        stats_layout=stats_layout,
    )


@pytest.mark.L0
@pytest.mark.parametrize(("h_q", "h_kv"), [(4, 4), (8, 2), (8, 1)], ids=["mha", "gqa", "mqa"])
@torch_fork_set_rng(seed=3)
def test_dsl_sm120_grouped_query_attention(h_q: int, h_kv: int):
    _run_case(batch=2, h_q=h_q, h_kv=h_kv, s_q=256, s_kv=256, head_dim=64)


# --- PackGQA: q_tile/G tokens x G query heads per tile -------
@pytest.mark.L0
@pytest.mark.parametrize(
    "h_q,h_kv",
    [(8, 4), (8, 2), (8, 1), (16, 1)],
    ids=["g2", "g4", "g8_mqa", "g16_mqa"],
)
@torch_fork_set_rng(seed=0)
def test_dsl_sm120_pack_gqa_ratios(h_q: int, h_kv: int):
    """Packed plans across GQA ratios (incl. MQA)."""
    _run_case(batch=2, h_q=h_q, h_kv=h_kv, s_q=40, s_kv=256, head_dim=128, is_causal=True, pack_gqa=True, check_stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("s_q", [4, 16, 25], ids=["subspan", "exact_span", "tail"])
@torch_fork_set_rng(seed=1)
def test_dsl_sm120_pack_gqa_tiles(s_q: int):
    """Packed tile-geometry edges at G=8, q_tile=128 (token span 16/tile)."""
    _run_case(batch=1, h_q=64, h_kv=8, s_q=s_q, s_kv=256, head_dim=128, is_causal=True, q_tile=128, kv_tile=128, pack_gqa=True, check_stats=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=2)
def test_dsl_sm120_pack_gqa_tile64():
    """Packed at q_tile=64 with a group that divides it (8/2 -> G=4: 16 tokens in all 64 rows, no dead rows)."""
    _run_case(batch=2, h_q=8, h_kv=2, s_q=24, s_kv=192, head_dim=64, is_causal=True, q_tile=64, kv_tile=64, pack_gqa=True, check_stats=True)


@pytest.mark.L0
@pytest.mark.parametrize(
    "mask",
    ["none", "causal", "causal_br", "swa", "band_right", "padded_qtrim", "sink_swa"],
)
@torch_fork_set_rng(seed=3)
def test_dsl_sm120_pack_gqa_features(mask: str):
    """Packed plans x the dense mask/sink/trim envelope, stats checked."""
    kw: dict = dict(batch=2, h_q=8, h_kv=2, s_q=40, s_kv=256, head_dim=128, pack_gqa=True, check_stats=True)
    if mask == "causal":
        kw.update(is_causal=True)
    elif mask == "causal_br":
        kw.update(is_causal=True, causal_bottom_right=True, window_size_right=0)
    elif mask == "swa":
        kw.update(is_causal=True, window_size_left=16)
    elif mask == "band_right":
        kw.update(window_size_right=8)
    elif mask == "padded_qtrim":
        kw.update(
            s_q=128,
            seq_q_lens=torch.tensor([37, 90], dtype=torch.int32, device="cuda"),
            seq_kv_lens=torch.tensor([180, 240], dtype=torch.int32, device="cuda"),
        )
    elif mask == "sink_swa":
        kw.update(is_causal=True, window_size_left=16, with_sink=True)
    _run_case(**kw)


@pytest.mark.L1
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=["bf16"])
@pytest.mark.parametrize("s_q, h_kv", [(1, 8), (127, 8), (127, 1)], ids=["s1-g8", "s127-g8", "s127-mqa64"])
@torch_fork_set_rng(seed=4)
def test_dsl_sm120_pack_gqa_deep(dtype: torch.dtype, s_q: int, h_kv: int):
    """Packed multi-tile / odd-length row spaces, bf16."""
    _run_case(batch=1, h_q=64, h_kv=h_kv, s_q=s_q, s_kv=2048, head_dim=128, dtype=dtype, is_causal=True, pack_gqa=True)


# --- PackGQA with tile_q % G != 0: q_tile // G tokens, the rows past them dead
@pytest.mark.L0
@pytest.mark.parametrize(
    "h_q,head_dim,tiles",
    [
        (24, 128, (128, 128)),  # G=6: 21 tokens in 126 live rows
        (24, 128, (64, 64)),  # G=6: 10 tokens in 60 live rows; the tile at token 60 crosses key 64
        (20, 128, (128, 64)),  # G=5: 25 tokens in 125 live rows; the tile at token 50 crosses key 64
        (12, 128, (64, 64)),  # G=3: 21 tokens in 63 live rows
        (24, 256, (128, 64)),  # G=6 on the D=256 template: 21 tokens in 126 live rows
        (28, 256, (128, 64)),  # G=7 on the D=256 template: 18 tokens in 126 live rows; token 54 crosses key 64
        (24, 512, (64, 32)),  # G=6 on the D=512 template (TMA Q); the tile at token 30 crosses key 32
    ],
    ids=["g6_128x128", "g6_64x64", "g5_128x64", "g3_64x64", "g6_d256", "g7_d256", "g6_d512"],
)
@torch_fork_set_rng(seed=5)
def test_dsl_sm120_pack_gqa_tile_q_not_divisible(h_q: int, head_dim: int, tiles: tuple[int, int]):
    """A group the tile does not divide packs on every template; its dead rows (zero Q) never store, or
    they would land on the next tile's first token. Top-left causal over 70 tokens starts
    packed tiles off the KV grid, so the diagonal can straddle one more KV tile than the token span."""
    _run_case(batch=2, h_q=h_q, h_kv=4, s_q=70, s_kv=280, head_dim=head_dim, is_causal=True, q_tile=tiles[0], kv_tile=tiles[1], pack_gqa=True, check_stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("mask", ["decode", "mtp_causal_br_sink", "swa_sink", "padded_qtrim"])
@torch_fork_set_rng(seed=6)
def test_dsl_sm120_pack_gqa_tile_q_not_divisible_features(mask: str):
    """GQA 6 packed x the decode shapes (the heuristics' packed plan, split or not) and the dense
    mask / sink / trim envelope, stats checked."""
    kw: dict = dict(batch=2, h_q=24, h_kv=4, s_q=40, s_kv=256, head_dim=128, pack_gqa=True, check_stats=True)
    if mask == "decode":
        kw.update(s_q=1, s_kv=4133)
    elif mask == "mtp_causal_br_sink":
        kw.update(s_q=4, s_kv=4133, is_causal=True, causal_bottom_right=True, window_size_right=0, with_sink=True)
    elif mask == "swa_sink":
        kw.update(is_causal=True, window_size_left=16, with_sink=True)
    elif mask == "padded_qtrim":
        kw.update(
            seq_q_lens=torch.tensor([37, 13], dtype=torch.int32, device="cuda"),
            seq_kv_lens=torch.tensor([180, 240], dtype=torch.int32, device="cuda"),
        )
    _run_case(**kw)


@pytest.mark.L0
def test_dsl_sm120_pack_gqa_admits_any_ratio_up_to_the_tile():
    """Every template packs groups up to its tile; wide half also packs larger subgroups."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    def api(h_q: int, h_kv: int, d: int, q_tile: int):
        q = _bhsd(1, h_q, 8, d, torch.float16)
        kv = _bhsd(1, h_kv, 64, d, torch.float16)
        return SdpaFwdDslSm120(sample_q=q, sample_k=kv, sample_v=kv, sample_o=torch.empty_like(q), tile_m=q_tile, pack_gqa=True)

    for d, q_tile in ((128, 64), (256, 128), (512, 64)):
        assert api(24, 4, d, q_tile).check_support()
        if d == 512:
            assert api(2 * q_tile, 1, d, q_tile).check_support()
            assert api(3 * q_tile, 2, d, q_tile).check_support()
            with pytest.raises(ValueError, match="common subgroup"):
                api(q_tile + 1, 1, d, q_tile).check_support()
        else:
            with pytest.raises(ValueError, match=rf"h_q/h_kv <= q_tile \({q_tile}\)"):
                api(2 * q_tile, 1, d, q_tile).check_support()


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dq,dv,group", [(512, 512, 128), (512, 512, 96), (384, 320, 66), (576, 512, 128), (576, 512, 96)])
@torch_fork_set_rng(seed=83417)
def test_dsl_sm120_wide_partial_pack_dense(dtype, dq, dv, group):
    """Subgroups preserve full KV-head sharing, causal positions, sinks and Stats."""
    q = _bhsd(2, 2 * group, 3, dq, dtype)
    k = _bhsd(2, 2, 65, dq, dtype)
    v = _bhsd(2, 2, 65, dv, dtype)
    sinks = torch.linspace(-0.5, 0.5, 2 * group, device="cuda").view(1, 2 * group, 1, 1)
    out, stats = _run_dsl_graph(
        q,
        k,
        v,
        scale=dq**-0.5,
        is_causal=True,
        causal_bottom_right=True,
        sinks=sinks,
        q_tile=64,
        kv_tile=32,
        pack_gqa=True,
        return_stats=True,
        explicit_plan=True,
    )
    qc, kc, vc = (t.cpu().double() for t in (q, k, v))
    want = torch.empty(out.shape, dtype=torch.float64)
    want_stats = torch.empty(stats.shape, dtype=torch.float64)
    mask = torch.arange(65)[None, :] > torch.arange(3)[:, None] + 62
    for batch in range(2):
        for kv_head in range(2):
            for first in range(kv_head * group, (kv_head + 1) * group, 16):
                last = min(first + 16, (kv_head + 1) * group)
                scores = (qc[batch, first:last].reshape(-1, dq) @ kc[batch, kv_head].T) * dq**-0.5
                scores.masked_fill_(mask.repeat(last - first, 1), -torch.inf)
                sink = sinks.flatten()[first:last].cpu().double().repeat_interleave(3).view(-1, 1)
                full = torch.cat((scores, sink), dim=1)
                want[batch, first:last] = (full.softmax(-1)[:, :65] @ vc[batch, kv_head]).reshape(last - first, 3, dv)
                want_stats[batch, first:last] = full.logsumexp(-1).reshape(last - first, 3, 1)
    torch.testing.assert_close(out.cpu().double(), want, atol=0.004, rtol=0.004)
    torch.testing.assert_close(stats.cpu().double(), want_stats, atol=0.0006, rtol=0)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group,split_kv", [(96, 1), (96, 3), (128, 1), (128, 3)])
def test_dsl_sm120_wide_partial_pack_paged(dtype, group, split_kv, monkeypatch):
    from test_sdpa_fwd_paged_sm120 import test_sm120_frost_paged_native_rebind_replay as run

    run(
        dtype,
        2,
        True,
        False,
        16,
        monkeypatch,
        dims=(512, 512),
        h=2 * group,
        sq=5,
        tile_m=64,
        tile_n=32,
        packed=True,
        split_kv=split_kv,
        mask="br_swa",
        sink=True,
        explicit_plan=True,
        capture_adapter=True,
    )


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["prefill", "wide", "decode", "mixed"])
def test_dsl_sm120_paged_vector_loop_rebind(dtype, mode, monkeypatch):
    """The shared page-copy loop covers large tiles and its smaller callers."""
    from test_sdpa_fwd_paged_sm120 import test_sm120_frost_paged_native_rebind_replay as run

    d = 512 if mode == "wide" else 128
    tile_m = 32 if mode == "decode" else 64 if mode == "wide" else 128
    tile_n = 16 if mode == "decode" else 32 if mode == "wide" else 128
    run(
        dtype,
        2,
        True,
        False,
        256,
        monkeypatch,
        dims=(d, d),
        sq=7 if mode in ("decode", "wide") else 129,
        tile_m=tile_m,
        tile_n=tile_n,
        packed=True,
        split_kv=3 if mode in ("decode", "wide") else 1,
        mask="br_swa",
        sink=True,
        explicit_plan=True,
        capture_adapter=True,
        kv_dtype=(torch.float8_e4m3fn if dtype == torch.float16 else torch.float8_e5m2) if mode == "mixed" else None,
    )


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
def test_dsl_sm120_paged_vector_loop_determinism(dtype, packed):
    from test_sdpa_fwd_paged_sm120 import test_sm120_frost_paged_width_determinism as run

    run(dtype, (128, 128), packed, tile_m=128, tile_n=128)


@pytest.mark.L0
@pytest.mark.parametrize(
    "dtype,kv_dtype",
    [
        pytest.param(torch.float16, None, id="f16-half-kv"),
        pytest.param(torch.bfloat16, None, id="bf16-half-kv"),
        pytest.param(torch.float16, torch.float8_e4m3fn, id="f16-e4m3-kv"),
        pytest.param(torch.bfloat16, torch.float8_e5m2, id="bf16-e5m2-kv"),
    ],
)
def test_dsl_sm120_small_page_cache_determinism(dtype, kv_dtype):
    """A full KV tile spans sixteen pages; the next tile has one live row."""
    from test_sdpa_fwd_paged_sm120 import test_sm120_frost_paged_width_determinism as run

    run(
        dtype,
        (128, 128),
        True,
        tile_m=128,
        tile_n=128,
        kv_dtype=kv_dtype,
        page=8,
        blocks=35,
        kv_lengths=[257, 129, 0, 247, 1],
    )


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("gpu_exclusive")
@pytest.mark.parametrize(
    "dtype,kv_dtype",
    [
        pytest.param(torch.float16, None, id="fp16-half-kv"),
        pytest.param(torch.bfloat16, None, id="bf16-half-kv"),
        pytest.param(torch.float16, torch.float8_e4m3fn, id="fp16-e4m3-kv"),
        pytest.param(torch.bfloat16, torch.float8_e5m2, id="bf16-e5m2-kv"),
    ],
)
def test_dsl_sm120_paged_vector_loop_warm(dtype, kv_dtype):
    from test_sdpa_fwd_paged_sm120 import _case, _check
    from warm_stress import StressCase, assert_warm_stress

    g, nodes, bufs, workspace, o_storage, stats_storage = _case(
        dtype, 2, 256, True, False, h=16, sq=4096, tile_m=128, tile_n=128, explicit_plan=True, kv_dtype=kv_dtype
    )
    pack = {nodes[name]: tensor for name, tensor in bufs.items()}

    def execute():
        g.execute(pack, workspace)

    execute()
    _check(bufs, 256)
    # The live K length is 259: three K/V tiles, two refills in each CTA.
    assert_warm_stress(
        StressCase(
            "SM120 paged D128 cooperative half copies or FP8 widening",
            execute,
            {"o_storage": o_storage, "stats_storage": stats_storage},
            thread_blocks=2 * 16 * (4096 // 128),
            refills_per_launch=2,
        ),
        warm=256,
        poisoned=256,
    )


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("gpu_exclusive")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_dsl_sm120_paged_decode_async_warm(dtype):
    from cudnn.sdpa.fwd.config_sm120 import decode_kv_stage, decode_num_stages
    from test_sdpa_fwd_paged_sm120 import _case, _check
    from warm_stress import StressCase, assert_warm_stress

    stage = decode_kv_stage(64, 64)
    depth = decode_num_stages(64, 64, 16)
    refills = math.ceil(1027 / stage) - depth
    assert refills > 0
    g, nodes, bufs, workspace, o_storage, stats_storage = _case(
        dtype, 2, 1024, True, False, h=16, sq=512, dims=(64, 64), packed=True, tile_m=16, tile_n=stage, explicit_plan=True
    )
    pack = {nodes[name]: tensor for name, tensor in bufs.items()}

    def execute():
        g.execute(pack, workspace)

    execute()
    _check(bufs, 1024)
    # GQA=8 gives two query tokens per M16 tile and two head groups.
    # Request zero has 512 CTAs walking 33 stages through the 12-slot ring,
    # reusing 21 slots; request one's 512 CTAs are the empty-KV control.
    assert_warm_stress(
        StressCase(
            "SM120 paged D64 asynchronous decode copies",
            execute,
            {"o_storage": o_storage, "stats_storage": stats_storage},
            thread_blocks=2 * 2 * (512 // 2),
            refills_per_launch=refills,
        ),
        warm=256,
        poisoned=256,
    )


@pytest.mark.L0
@pytest.mark.parametrize("head_dim,kv_tile", [(128, 64), (256, 64), (512, 32)], ids=["d128", "d256", "d512"])
@torch_fork_set_rng(seed=7)
def test_dsl_sm120_pack_gqa_dead_rows_never_store(head_dim: int, kv_tile: int):
    """A packed tile's dead rows map onto the next tile's first token (row r -> token r // G). Under LPT every
    head's last Q tile is dispatched before any first one, and 384 of them outlast one wave, so a dead-row store
    would land after the next tile's live store and overwrite it."""
    _require_dsl()
    from cudnn.frost.tile_dsl.constants import SCHED_LPT
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    q = _bhsd(96, 24, 20, head_dim, torch.float16)
    k = _bhsd(96, 4, 256, head_dim, torch.float16)
    v = _bhsd(96, 4, 256, head_dim, torch.float16)
    o = torch.empty_like(q)
    lse = torch.empty(96, 24, 20, dtype=torch.float32, device="cuda")
    # G = 6 at 64 rows: two tiles of 10 tokens per packed head, rows 60-63 dead.
    api = SdpaFwdDslSm120(
        sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse, is_causal=True, tile_m=64, tile_n=kv_tile, pack_gqa=True, sched_policy=SCHED_LPT
    )
    assert api.check_support()
    api.compile()
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")
    api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, lse_tensor=lse)
    torch.cuda.synchronize()
    expected, expected_lse = _ref_sdpa_full(q, k, v, scale=1.0 / math.sqrt(head_dim), is_causal=True, return_stats=True)
    torch.testing.assert_close(o.float(), expected, atol=0.1, rtol=5e-2)
    torch.testing.assert_close(lse, expected_lse, atol=2e-2, rtol=2e-2)


@pytest.mark.L0
@torch_fork_set_rng(seed=4)
def test_dsl_sm120_causal_swa():
    """Causal sliding-window attention: keep q-W <= kv <= q."""

    _run_case(
        h_q=8,
        h_kv=2,
        s_q=384,
        s_kv=384,
        head_dim=64,
        is_causal=True,
        window_size_left=200,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=5)
def test_dsl_sm120_causal_bottom_right():
    """Bottom-right causal attention with S_q != S_kv."""

    _run_case(
        h_q=8,
        h_kv=2,
        s_q=128,
        s_kv=256,
        head_dim=64,
        is_causal=True,
        causal_bottom_right=True,
    )


@pytest.mark.L0
@pytest.mark.parametrize(
    ("head_dim", "head_dim_v"),
    [(72, 72), (104, 72), (8, 8), (200, 136)],
    ids=["d72", "mixed104x72", "d8_min", "d200x136"],
)
@torch_fork_set_rng(seed=34)
def test_dsl_sm120_head_dim_envelope(head_dim: int, head_dim_v: int):
    """Head dims that are multiples of 8 but not 16: the kernel compiles at
    tiles rounded up to 16 and the per-chunk TMA copies zero-fill columns
    past the actual extents — S, softmax, and P@V are bit-identical to the
    unpadded problem, and O stores clip at the actual D_V."""
    _run_case(batch=2, h_q=4, h_kv=4, s_q=192, s_kv=256, head_dim=head_dim, head_dim_v=head_dim_v, is_causal=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=35)
def test_dsl_sm120_head_dim_envelope_features():
    """The envelope composed with the feature family: padded + stats (LSE
    trim with pad columns), sink, and a THD ragged batch — plus a d=248 case
    on the d256 flavor, whose kv_tile=64 exercises the per-chunk XOR phase at
    the smaller tile."""
    seq_q_lens = torch.tensor([150, 96], dtype=torch.int32, device="cuda")
    seq_kv_lens = torch.tensor([200, 128], dtype=torch.int32, device="cuda")
    _run_case(
        batch=2,
        h_q=4,
        h_kv=2,
        s_q=192,
        s_kv=256,
        head_dim=104,
        head_dim_v=72,
        seq_q_lens=seq_q_lens,
        seq_kv_lens=seq_kv_lens,
        check_stats=True,
    )
    _run_case(batch=2, h_q=4, h_kv=4, s_q=128, s_kv=128, head_dim=88, dtype=torch.bfloat16, with_sink=True, check_stats=True)
    # Envelope pad columns and a ragged S_kv tail in the SAME rightmost
    # tile: both zero-fill mechanisms at once, with the LSE checked.
    _run_case(batch=2, h_q=4, h_kv=4, s_q=192, s_kv=300, head_dim=104, head_dim_v=72, check_stats=True)
    _run_case(head_dim=248, head_dim_v=248, s_q=128, s_kv=128)  # d256 flavor: (64, 64)
    _run_case(head_dim=256, head_dim_v=248, s_q=128, s_kv=128)  # d256 flavor, padded on the V side only
    _run_thd_case(
        seq_q_lens=[130, 70],
        seq_kv_lens=[130, 70],
        h_q=4,
        h_kv=2,
        head_dim=104,
        head_dim_v=72,
        is_causal=True,
        check_stats=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=36)
def test_dsl_sm120_right_band():
    """diagonal_band_right_bound > 0: the causal machinery with the diagonal
    widened right by a compile-time constant R (keep j <= diag + R,
    inclusive). Cases: TOP_LEFT band; BOTTOM_RIGHT band (a band graph is
    NON-causal in cuDNN's vocabulary — no causal flag involved); a full band
    (left + right bounds); R + stats; R across a ragged S_kv tail."""

    _run_case(batch=2, h_q=4, h_kv=4, s_q=256, s_kv=256, window_size_right=32)
    _run_case(batch=2, h_q=4, h_kv=4, s_q=192, s_kv=320, causal_bottom_right=True, window_size_right=48)
    _run_case(batch=2, h_q=4, h_kv=4, s_q=256, s_kv=256, window_size_left=64, window_size_right=32)
    _run_case(batch=2, h_q=8, h_kv=2, s_q=256, s_kv=256, window_size_right=100, check_stats=True)
    _run_case(batch=2, h_q=4, h_kv=4, s_q=256, s_kv=300, window_size_right=32)
    # BR band + SWA + per-batch lengths: the runtime per-batch diagonal
    # offset, the R-shifted right edge, and the UNSHIFTED left anchor in
    # one launch.
    seq_q_lens = torch.tensor([230, 120], dtype=torch.int32, device="cuda")
    seq_kv_lens = torch.tensor([180, 240], dtype=torch.int32, device="cuda")
    _run_case(
        batch=2,
        h_q=4,
        h_kv=4,
        s_q=256,
        s_kv=256,
        causal_bottom_right=True,
        window_size_right=48,
        window_size_left=96,
        seq_q_lens=seq_q_lens,
        seq_kv_lens=seq_kv_lens,
    )
    # kv_tile=64 (the d256 flavor's, at d=248) with R a multiple of the tile:
    # the 3-step masked frontier at the smaller tile.
    _run_case(head_dim=248, head_dim_v=248, s_q=128, s_kv=128, window_size_right=64)
    # Degenerate R >= S_kv: the widened bound clamps to full visibility.
    _run_case(batch=2, h_q=4, h_kv=4, s_q=128, s_kv=128, window_size_right=200)


@pytest.mark.L1
@torch_fork_set_rng(seed=37)
def test_dsl_sm120_thd_right_band():
    """THD + TOP_LEFT right band: per-sequence diagonals each widened by R,
    with the ragged Stats checked."""

    _run_thd_case(seq_q_lens=[130, 70], seq_kv_lens=[130, 70], window_size_right=24, check_stats=True)
    # BOTTOM_RIGHT band under THD: each sequence's own diagonal, widened.
    _run_thd_case(seq_q_lens=[100, 60], seq_kv_lens=[180, 120], causal_bottom_right=True, window_size_right=24, check_stats=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=33)
def test_dsl_sm120_ragged_skv_tail():
    """S_kv not a multiple of the KV tile, served natively (skv_tile=0): the
    kernel's first masked step covers the partial rightmost tile in every
    configuration — no padding mask, no synthesized lengths.

    Cases: dense unmasked; top-left causal with S_q > S_kv (the corner causal_covers_tail
    excludes); causal + sliding window across a ragged tail; ragged tail with
    the LSE checked."""

    _run_case(batch=2, h_q=4, h_kv=4, s_q=256, s_kv=300, head_dim=128)
    _run_case(batch=2, h_q=4, h_kv=4, s_q=384, s_kv=200, head_dim=128, is_causal=True)
    _run_case(batch=2, h_q=4, h_kv=4, s_q=256, s_kv=300, head_dim=128, is_causal=True, window_size_left=96)
    _run_case(batch=2, h_q=8, h_kv=2, s_q=192, s_kv=333, head_dim=64, check_stats=True)
    _run_case(batch=2, h_q=4, h_kv=4, s_q=128, s_kv=40, head_dim=128)  # num_kv_tiles == 1, tail-only tile


@pytest.mark.L0
@torch_fork_set_rng(seed=6)
def test_dsl_sm120_padded():
    """Per-batch Q and KV lengths, both genuinely shorter than the padded
    shapes so the Q-row trim (O := 0) and the KV column mask are exercised."""

    seq_q_lens = torch.tensor([230, 120], dtype=torch.int32, device="cuda")
    seq_kv_lens = torch.tensor([180, 240], dtype=torch.int32, device="cuda")
    _run_case(
        batch=2,
        h_q=8,
        h_kv=8,
        s_q=256,
        s_kv=256,
        head_dim=64,
        seq_q_lens=seq_q_lens,
        seq_kv_lens=seq_kv_lens,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=7)
def test_dsl_sm120_bfloat16_and_tile_variants():
    _run_case(
        head_dim=128,
        dtype=torch.bfloat16,
        q_tile=64,
        kv_tile=64,
        is_causal=True,
        scale=0.5,
    )


# --- d512 flavor (MQA / GQA at head_dim 512) -------
@pytest.mark.L0
@pytest.mark.parametrize("mask", ["none", "causal", "causal_br", "swa128", "band_right", "padded_qtrim", "sink_swa"])
@torch_fork_set_rng(seed=40)
def test_dsl_sm120_d512_features(mask: str):
    """The d512 flavor x the dense mask / sink / trim envelope, stats checked,
    on an MQA head layout (many Q heads over one KV head)."""
    kw: dict = dict(batch=2, h_q=8, h_kv=1, s_q=320, s_kv=320, head_dim=512, check_stats=True)
    if mask == "causal":
        kw.update(is_causal=True)
    elif mask == "causal_br":
        kw.update(is_causal=True, causal_bottom_right=True, window_size_right=0, s_q=200)
    elif mask == "swa128":
        kw.update(is_causal=True, window_size_left=128)
    elif mask == "band_right":
        kw.update(window_size_right=8)
    elif mask == "padded_qtrim":
        kw.update(
            seq_q_lens=torch.tensor([37, 290], dtype=torch.int32, device="cuda"),
            seq_kv_lens=torch.tensor([180, 300], dtype=torch.int32, device="cuda"),
        )
    elif mask == "sink_swa":
        kw.update(is_causal=True, window_size_left=128, with_sink=True)
    _run_case(**kw)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@torch_fork_set_rng(seed=41)
def test_dsl_sm120_d512_envelope_504(dtype: torch.dtype):
    """504 rides the d512 template with TMA zero-filled pad columns, on both
    sides and on the V side only; the ragged S_kv tail shares the rightmost tile."""
    _run_case(head_dim=504, head_dim_v=504, s_q=192, s_kv=200, dtype=dtype, is_causal=True, check_stats=True)
    _run_case(head_dim=512, head_dim_v=504, s_q=128, s_kv=128, dtype=dtype)


@pytest.mark.L0
@torch_fork_set_rng(seed=42)
def test_dsl_sm120_d512_pack_gqa_mqa():
    """PackGQA on the d512 flavor's q_tile=64: G=64 Q heads x one token per
    tile (an MQA decode step) and G=8 x 8 tokens."""
    _run_case(batch=2, h_q=64, h_kv=1, s_q=3, s_kv=512, head_dim=512, is_causal=True, pack_gqa=True, check_stats=True)
    _run_case(batch=1, h_q=8, h_kv=1, s_q=40, s_kv=256, head_dim=512, is_causal=True, pack_gqa=True, check_stats=True)


@pytest.mark.L1
@torch_fork_set_rng(seed=44)
def test_dsl_sm120_d512_pack_gqa_sliding_window():
    """Packed units under a sliding window, the graph path's choice for windowed
    GQA / MQA on this flavor (plain-LPT walk): G=64 x one token per unit on a
    grid of 1024 units that the persistent CTAs walk in several rounds, and G=8
    x 8 tokens on two batches; stats checked."""
    _run_case(
        batch=1, h_q=64, h_kv=1, s_q=1024, s_kv=1024, head_dim=512, dtype=torch.bfloat16, is_causal=True, window_size_left=128, pack_gqa=True, check_stats=True
    )
    _run_case(batch=2, h_q=8, h_kv=1, s_q=320, s_kv=320, head_dim=512, is_causal=True, window_size_left=128, pack_gqa=True, check_stats=True)


@pytest.mark.L1
@torch_fork_set_rng(seed=43)
def test_dsl_sm120_d512_long_causal_bf16():
    """A multi-wave causal grid on an MQA head layout at head_dim 512 (bf16)."""
    _run_case(batch=1, h_q=16, h_kv=1, s_q=2048, s_kv=2048, head_dim=512, dtype=torch.bfloat16, is_causal=True, check_stats=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsl_sm120_thd_padded_stats_execute_checks_the_buffer():
    """The f16 THD path binds a per-batch padded Stats buffer through the
    DECLARED (b, h, s_max) strides and seeds it with -inf; execute() must
    reject a buffer that is not exactly B*H_q*s_max fp32 values BEFORE the
    seed (a 60-byte bf16 buffer would otherwise take a 120-byte fp32 fill)."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    b, h, s, d = 2, 4, 256, 128
    q, k, v = (_bhsd(b, h, s, d, torch.float16) for _ in range(3))
    o = torch.empty_like(q)
    lse = torch.full((b, h, s), float("nan"), dtype=torch.float32, device="cuda")
    lens = torch.tensor([200, 150], dtype=torch.int32, device="cuda")
    api = SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse, thd=True, thd_stats_padded=True)
    assert api.check_support() and api.thd_stats_padded
    api.compile()
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")
    bad_dtype = lse.to(torch.bfloat16)
    with pytest.raises(ValueError, match="lse_tensor must be float32"):
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens, lse_tensor=bad_dtype)
    torch.cuda.synchronize()
    assert torch.isnan(bad_dtype).all()  # rejected before the seed: an fp32 -inf fill would have left 0 / -inf bf16 pairs
    with pytest.raises(ValueError, match="padded lse_tensor must have"):
        api.execute(
            workspace=ws,
            q_tensor=q,
            k_tensor=k,
            v_tensor=v,
            o_tensor=o,
            seq_q_lens=lens,
            seq_kv_lens=lens,
            lse_tensor=torch.empty(b, h, s + 1, dtype=torch.float32, device="cuda"),
        )
    with pytest.raises(ValueError, match="padded lse_tensor must have"):
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens, lse_tensor=lse[:, :, :-1])
    with pytest.raises(ValueError, match="lse_tensor must be on"):  # a host pointer would reach the raw CUDA fill
        api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens, lse_tensor=lse.cpu())
    api.execute(workspace=ws, q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens, lse_tensor=lse)
    torch.cuda.synchronize()
    for i, n in enumerate(lens.tolist()):
        assert torch.isfinite(lse[i, :, :n]).all(), f"batch {i}: valid rows not written"
        assert torch.isneginf(lse[i, :, n:]).all(), f"batch {i}: rows past the length are not -inf"


@pytest.mark.L1
@pytest.mark.parametrize("head_dim", [256, 512])
@pytest.mark.parametrize("stats_use_log2", [False, True], ids=["ln", "log2"])
@torch_fork_set_rng(seed=13)
def test_dsl_sm120_wide_stats(head_dim, stats_use_log2):
    _run_case(batch=2, h_q=4, h_kv=2, s_q=256, s_kv=256, head_dim=head_dim, check_stats=True, stats_use_log2=stats_use_log2, is_causal=True)


# Keep the convenience-wrapper regression in the explicit SM120 CI entry.
import native_forward_sm120_cases as _native_forward_checks


@pytest.mark.L0
@requires_dsl
class TestNativeSm120Strides:
    test_native_forward_uses_pointer_host = staticmethod(_native_forward_checks.test_native_forward_uses_pointer_host)
    test_native_typed_workspace_uses_current_view_origin = staticmethod(_native_forward_checks.test_native_typed_workspace_uses_current_view_origin)
    test_native_first_capture_rebinds_current_storage_and_stream = staticmethod(
        _native_forward_checks.test_native_first_capture_rebinds_current_storage_and_stream
    )
    test_native_default_stream_is_resolved_for_q_device = staticmethod(_native_forward_checks.test_native_default_stream_is_resolved_for_q_device)
    test_native_default_stream_with_another_device_current = staticmethod(_native_forward_checks.test_native_default_stream_with_another_device_current)
    test_native_invalid_operand_is_rejected_before_any_launch = staticmethod(_native_forward_checks.test_native_invalid_operand_is_rejected_before_any_launch)
    test_native_rejects_mxfp8_input_scales = staticmethod(_native_forward_checks.test_native_rejects_mxfp8_input_scales)
    test_native_amax_alias_checks_original_operand = staticmethod(_native_forward_checks.test_native_amax_alias_checks_original_operand)
    test_native_sf_alias_checks_original_operand = staticmethod(_native_forward_checks.test_native_sf_alias_checks_original_operand)
    test_native_physical_wide_batch_stride = staticmethod(_native_forward_checks.test_native_physical_wide_batch_stride)
    test_native_artifact_reloads_without_jit = staticmethod(_native_forward_checks.test_native_artifact_reloads_without_jit)
    test_native_block_output_matches_native_graph = staticmethod(_native_forward_checks.test_native_block_output_matches_native_graph)
    test_sm120_wrapper_supplies_workspace = staticmethod(_native_forward_checks.test_sm120_wrapper_supplies_workspace)
    test_compiled_workspace_query_uses_prepared_budget = staticmethod(_native_forward_checks.test_compiled_workspace_query_uses_prepared_budget)
    test_native_rejects_runtime_element_stride_and_broadcast = staticmethod(_native_forward_checks.test_native_rejects_runtime_element_stride_and_broadcast)
    test_native_explicit_stream_with_another_device_current = staticmethod(_native_forward_checks.test_native_explicit_stream_with_another_device_current)


@pytest.mark.L0
@pytest.mark.parametrize("batch", [33, 129])
@pytest.mark.parametrize("cu_lens", [False, True])
@torch_fork_set_rng(seed=1314)
def test_dsl_sm120_thd_parallel_prefix_batches(batch, cu_lens):
    """Partial warp batches with empty requests and poisoned capacity tails."""
    q = [(0, 17, 63, 65, 129)[i % 5] for i in range(batch)]
    kv = [(31, 0, 65, 127, 257)[i % 5] for i in range(batch)]
    _run_thd_case(seq_q_lens=q, seq_kv_lens=kv, h_q=4, h_kv=2, head_dim=128, cu_lens=cu_lens, nan_capacity_tail=True, check_stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("d_qk,d_v", [(64, 64), (128, 128), (192, 128), (256, 256), (512, 512)], ids=["d64", "d128", "d192x128", "d256", "d512"])
@pytest.mark.parametrize("mask", ["none", "causal", "padded_sink_bottom_right"])
@torch_fork_set_rng(seed=31)
def test_dsl_sm120_negative_attn_scale(d_qk, d_v, mask):
    """A negative attn_scale is folded into Q's sign so the raw-score row max still bounds P (#1435); before, every
    masked case returned NaN. The KV length is not a tile multiple, so "none" also masks a tail."""
    kw = dict(batch=2, h_q=4, h_kv=2, s_q=160, s_kv=200, head_dim=d_qk, head_dim_v=d_v, scale=-0.7 / math.sqrt(d_qk), check_stats=True)
    if mask == "causal":
        kw.update(is_causal=True)
    elif mask == "padded_sink_bottom_right":
        kw.update(
            is_causal=True,
            causal_bottom_right=True,
            with_sink=True,
            seq_q_lens=torch.tensor([150, 160], dtype=torch.int32, device="cuda").view(2, 1, 1, 1),
            seq_kv_lens=torch.tensor([180, 200], dtype=torch.int32, device="cuda").view(2, 1, 1, 1),
        )
    _run_case(**kw)


@pytest.mark.L0
@pytest.mark.parametrize("d_qk,d_v", [(128, 128), (256, 256), (512, 512)], ids=["d128", "d256", "d512"])
@torch_fork_set_rng(seed=32)
def test_dsl_sm120_thd_negative_attn_scale(d_qk, d_v):
    """The packed path loads Q without TMA (the d512 kernel's register/shared-slot split included)."""
    _run_thd_case(
        seq_q_lens=[96, 0, 41],
        seq_kv_lens=[130, 7, 41],
        h_q=4,
        h_kv=2,
        head_dim=d_qk,
        head_dim_v=d_v,
        is_causal=True,
        causal_bottom_right=True,
        with_sink=True,
        check_stats=True,
        scale=-0.7 / math.sqrt(d_qk),
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=33)
def test_dsl_sm120_execute_scale_sign_must_match_the_plan():
    """The scale's sign is compiled into the plan (negate_scores), so an execute-time scale of the other sign is refused."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    b, h, s, d = 1, 2, 128, 128
    q, k, v = (_bhsd(b, h, s, d, torch.float16) for _ in range(3))
    o = torch.empty_like(q)
    for planned in (d**-0.5, -(d**-0.5)):
        api = SdpaFwdDslSm120(sample_q=q, sample_k=k, sample_v=v, sample_o=o, scale_softmax=planned)
        assert api.check_support()
        api.compile()
        with pytest.raises(ValueError, match="sign"):
            api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, scale_softmax=-planned)
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, scale_softmax=2 * planned)
        torch.cuda.synchronize()
        torch.testing.assert_close(o.float(), _ref_sdpa_full(q, k, v, scale=2 * planned), atol=0.1, rtol=5e-2)


# Keep native stride coverage in the architecture-specific CI entry.
from native_forward_stride_cases import check_native_dense_permutations as _native_dense_permutations


@pytest.mark.L0
@requires_dsl
class TestNativeDenseStrides:
    test_permutations = staticmethod(_native_dense_permutations)
