# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's tests/kda/test_batch_invariant_recurrent_kda.py,
# test_batch_invariant_kda_stateless.py, and test_batch_invariant_kda_verify.py (2cc98cb7b).

"""Forward determinism and batch-invariance tests for class ``kda.bf16.c16`` on SM100, SM103, and SM107.

Class ``kda.bf16.c16`` is a forward-only rollout and training-forward contract;
backward gradients are unsupported by contract (for training backward, callers
consume the exact chunk boundary states emitted via ``checkpoint_every_n_tokens=16``).
Every invariance comparison uses raw-byte equality via ``determinism_utils.assert_bitwise``.
"""

from __future__ import annotations

import gc
import importlib
import warnings
from pathlib import Path

import pytest
import torch

import cudnn
from determinism_utils import assert_bitwise, assert_golden, assert_replays
from cudnn.linear_attention.batch_invariant.kda import pool as bi_pool
from cudnn.linear_attention.batch_invariant.kda import spec as bi_spec
from cudnn.linear_attention.batch_invariant.kda.prefill_bt16 import (
    _state_kv_to_vk,
    _state_vk_to_kv,
    kda_chunked_mma_reference,
    run_kda_engine,
)

D = 128
LB = -5.0
KEYS = ("q", "k", "v", "g", "beta")
GOLDENS_DIR = Path(__file__).with_name("goldens")


def _skip_if_unsupported_device() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in set(bi_spec.KDA_ARCHS):
        pytest.skip("requires SM100, SM103, or SM107")
    qapi = importlib.import_module("cudnn.quantize.batch_invariant.api")

    try:
        qapi._require_cutedsl("batch-invariant recurrent KDA", torch.cuda.current_device())
    except ImportError as exc:
        pytest.skip(str(exc))


def make_params(h: int, seed: int = 1234, lower_bound: float = LB) -> dict:
    # Draw on CPU so inputs and goldens are SM-count independent across GPUs.
    gen = torch.Generator().manual_seed(seed + 7)
    return dict(
        A_log=(0.1 * torch.randn(h, generator=gen, dtype=torch.float32)).cuda(),
        dt_bias=(0.1 * torch.randn(h, D, generator=gen, dtype=torch.float32)).cuda(),
        lower_bound=lower_bound,
    )


def make_seq(length: int, h: int, seed: int, gate_offset: float = 0.0) -> dict:
    gen = torch.Generator().manual_seed(seed)
    return dict(
        q=torch.randn(length, h, D, generator=gen, dtype=torch.float32).to(torch.bfloat16).cuda(),
        k=torch.randn(length, h, D, generator=gen, dtype=torch.float32).to(torch.bfloat16).cuda(),
        v=torch.randn(length, h, D, generator=gen, dtype=torch.float32).to(torch.bfloat16).cuda(),
        g=(torch.randn(length, h, D, generator=gen, dtype=torch.float32) + gate_offset).to(torch.bfloat16).cuda(),
        beta=torch.randn(length, h, generator=gen, dtype=torch.float32).to(torch.bfloat16).cuda(),
        s0=(0.05 * torch.randn(h, D, D, generator=gen, dtype=torch.float32)).cuda(),
    )


def slice_seq(s: dict, a: int, b: int) -> dict:
    return {k: (s[k][a:b] if k != "s0" else s[k]) for k in s}


def new_pool(seqs: list[dict], slots: list[int]) -> torch.Tensor:
    h = seqs[0]["s0"].shape[0]
    pool = torch.zeros(len(slots) + max(slots) + 1, h, D, D, dtype=torch.float32, device="cuda")
    for s, sl in zip(seqs, slots, strict=True):
        pool[sl].copy_(s["s0"])
    return pool


def one_shot_engine(s: dict, p: dict, n: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct launch of the pinned BT = 16 engine kernel on a single sequence."""
    n = int(s["q"].shape[0]) if n is None else int(n)
    dev = s["q"].device
    h = int(s["q"].shape[1])
    out = torch.empty(1, n, h, D, dtype=torch.bfloat16, device=dev)
    st = s["s0"][None].clone()
    cu = torch.tensor([0, n], dtype=torch.int64, device=dev)
    order = torch.zeros(1, dtype=torch.int32, device=dev)
    run_kda_engine(
        q=s["q"][:n].contiguous()[None],
        k=s["k"][:n].contiguous()[None],
        v=s["v"][:n].contiguous()[None],
        g=s["g"][:n].contiguous()[None],
        a_log=p["A_log"].contiguous(),
        dt_bias=p["dt_bias"].reshape(h, D).contiguous(),
        beta=s["beta"][:n].contiguous()[None],
        cu_seqlens=cu,
        out=out,
        lower_bound=float(p["lower_bound"]),
        scale=D**-0.5,
        initial_state=st,
        final_state=st,
        seq_order=order,
    )
    return out[0], st[0]


def bi_prefill(pieces: list[dict], pool: torch.Tensor, slots: list[int], p: dict, **kw) -> torch.Tensor:
    dev = pool.device
    lens = [int(x["q"].shape[0]) for x in pieces]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int64, device=dev)
    cat = {key: torch.cat([x[key] for x in pieces], 0)[None] for key in KEYS}
    res = cudnn.ops.kimi_delta_attention_forward(
        cat["q"],
        cat["k"],
        cat["v"],
        cat["g"],
        cat["beta"],
        batch_invariant=True,
        initial_state=pool,
        output_final_state=True,
        cu_seqlens=cu,
        ssm_state_indices=torch.tensor(slots, dtype=torch.int32, device=dev),
        **p,
        **kw,
    )
    assert res["final_state"] is pool
    return res["output"][0]


def bi_decode(tokens: dict, pool: torch.Tensor, slots: list[int], p: dict, packed: bool = True, **kw) -> torch.Tensor:
    dev = pool.device
    B = int(tokens["q"].shape[0])
    ids = torch.tensor(slots, dtype=torch.int32, device=dev)
    if packed:
        args = {key: tokens[key][None] for key in KEYS}
        extra = dict(cu_seqlens=torch.arange(B + 1, dtype=torch.int64, device=dev))
    else:
        args = {key: tokens[key][:, None] for key in KEYS}
        extra = {}
    res = cudnn.ops.kimi_delta_attention_forward(
        args["q"],
        args["k"],
        args["v"],
        args["g"],
        args["beta"],
        batch_invariant=True,
        initial_state=pool,
        ssm_state_indices=ids,
        **p,
        **extra,
        **kw,
    )
    return res["output"].reshape(B, -1, D)


def token_at(s: dict, pos: int) -> dict:
    return {key: s[key][pos : pos + 1] for key in KEYS}


def gather_tokens(seqs: list[dict], positions: list[int]) -> dict:
    return {key: torch.cat([s[key][pos : pos + 1] for s, pos in zip(seqs, positions, strict=True)], 0) for key in KEYS}


def decode_range(s: dict, pool: torch.Tensor, slot: int, p: dict, start: int, stop: int) -> torch.Tensor:
    return torch.cat([bi_decode(token_at(s, pos), pool, [slot], p) for pos in range(start, stop)], 0)


# ---------------------------------------------------------------------------
# Host-only contract & Rule 7 DSL gates
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_supported_head_counts_and_cpu_rejection():
    assert [h for h in range(0, 34) if bi_spec.heads_supported(h)] == [*range(1, 11), 12, 16, 24, 32]
    assert bi_spec.heads_supported(96) and not bi_spec.heads_supported(20)
    h = 16
    x = torch.zeros(1, 4, h, D, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        cudnn.ops.kimi_delta_attention_forward(
            x,
            x,
            x,
            x,
            torch.zeros(1, 4, h, dtype=torch.bfloat16),
            batch_invariant=True,
            A_log=torch.zeros(h),
            dt_bias=torch.zeros(h, D),
            lower_bound=LB,
        )


@pytest.mark.L0
def test_rule7_dsl_floor_and_sm107_compiler_decline(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    qapi = importlib.import_module("cudnn.quantize.batch_invariant.api")

    h = 16
    dev = torch.device("cuda")
    x = torch.zeros(1, 2, h, D, dtype=torch.bfloat16, device=dev)
    b = torch.zeros(1, 2, h, dtype=torch.bfloat16, device=dev)
    a_log = torch.zeros(h, dtype=torch.float32, device=dev)
    dt_bias = torch.zeros(h, D, dtype=torch.float32, device=dev)

    monkeypatch.setattr(qapi, "cutedsl_requirement_error", lambda what, floor=None: f"{what} needs nvidia-cutlass-dsl >= 4.8.0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (10, 0))
    with pytest.raises(ImportError, match="4.8.0"):
        cudnn.ops.kimi_delta_attention_forward(x, x, x, x, b, batch_invariant=True, A_log=a_log, dt_bias=dt_bias)

    monkeypatch.setattr(qapi, "cutedsl_requirement_error", lambda what, floor=None: None)
    monkeypatch.setattr(qapi, "cutedsl_arch_requirement_error", lambda cc: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (10, 7))
    monkeypatch.setattr(qapi, "_dsl_compiler_version", lambda: (12, 9))
    with pytest.raises(ImportError, match="13.4"):
        cudnn.ops.kimi_delta_attention_forward(x, x, x, x, b, batch_invariant=True, A_log=a_log, dt_bias=dt_bias)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.host_only(100)
def test_prefill_ptx_pins_consume_then_arrive_and_unaligned_subset_barriers(tmp_path):
    """Pin Rule 11 stage-release dependence (`consume_then_arrive`) and unaligned subset barriers (`barrier.sync`) in PTX."""
    from cudnn.frost.buffers import cutedsl_requirement_error

    err = cutedsl_requirement_error("batch-invariant recurrent KDA", floor=(4, 8, 0))
    if err is not None:
        pytest.skip(err)
    import os
    import re
    import subprocess
    import sys
    import textwrap
    import warm_stress

    probe = textwrap.dedent("""
        import glob, sys
        from pathlib import Path
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import make_fake_stream
        import cudnn.linear_attention.batch_invariant.kda.prefill_bt16 as p16

        dump = Path(sys.argv[1])
        fakes = p16._engine_fakes(
            cutlass.BFloat16,
            cutlass.Float32,
            has_state_in=True,
            has_state_out=True,
            has_state_ckpt=False,
            has_state_indices=False,
            has_checkpoint_state_indices=False,
            gate_dtype=cutlass.BFloat16,
        )
        cute.compile(
            p16.host_engine,
            *fakes,
            True,
            -5.0 * p16.LOG2_E,
            p16.THREADS_PER_CTA,
            cutlass.BFloat16,
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --gpu-arch=sm_100a --keep-ptx",
        )
        ptx_files = sorted(glob.glob(str(dump / "*.ptx")))
        assert ptx_files, "no PTX emitted"
        Path(sys.argv[2]).write_text(Path(ptx_files[0]).read_text())
        """)
    pkg_parent = str(Path(cudnn.__file__).resolve().parents[1])
    out_ptx = tmp_path / "engine.ptx"
    env = dict(
        os.environ,
        CUTE_DSL_KEEP="ptx",
        CUTE_DSL_DUMP_DIR=str(tmp_path),
        CUTE_DSL_ARCH="sm_100a",
        PYTHONPATH=pkg_parent + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )
    subprocess.run([sys.executable, "-c", probe, str(tmp_path), str(out_ptx)], env=env, check=True, timeout=300)
    ptx_text = out_ptx.read_text()
    entries = ptx_text.split(".visible .entry ")
    kernel_ptx = next(e for e in entries[1:] if e.startswith("cudnn_kernel_cutlass_kernel_"))

    # 5 ld.shared release sites (super_mma raw_beta, CG0 main+tail raw_q/k/gate, CG1 chunk0+steady raw_beta+raw_v)
    sites = warm_stress.assert_release_dependence(kernel_ptx, sites=5, words=2)
    # Plus 2 ldmatrix-only operand_smem_consumed release sites (super_mma KK, epilogue QK) using predicated arrive
    predicated = [s for s in sites if s.text.startswith("@%p") and "mbarrier.arrive.shared::cta.b64" in s.text]
    assert len(predicated) == 7, [s.text for s in predicated]

    # Subset named barriers (IDs 1, 2, 3) must use unaligned `barrier.sync`, never aligned `bar.sync`
    assert re.search(r"\bbarrier\.sync\s+2,\s*160\s*;", kernel_ptx), "missing unaligned TMEM subset barrier"
    assert not re.search(r"\bbar\.sync\s+[123],", kernel_ptx), "subset barrier lowered as aligned bar.sync"


# ---------------------------------------------------------------------------
# L0 Numerical Reference, Replay, Batch Invariance, Decode, Extend, Verify, Goldens
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("gate_name,gate_offset", [("steep", 0.0), ("long", -6.0)])
@pytest.mark.parametrize("h", [8, 12, 16])
def test_forward_reference_replay_and_prefill_decode_parity(h: int, gate_name: str, gate_offset: float):
    _skip_if_unsupported_device()
    p = make_params(h, seed=100 + h)
    length = 64
    s = make_seq(length, h, seed=200 + h + (1 if gate_name == "long" else 0), gate_offset=gate_offset)

    # 1. Independent numerical reference check (kda_chunked_mma_reference in FP32 with MMA rounding).
    ref_engine, ref_state = one_shot_engine(s, p)
    out_ref_hm, state_ref_kv = kda_chunked_mma_reference(
        s["q"][None].permute(0, 2, 1, 3),
        s["k"][None].permute(0, 2, 1, 3),
        s["v"][None].permute(0, 2, 1, 3),
        s["g"][None].permute(0, 2, 1, 3),
        s["beta"][None].permute(0, 2, 1),
        _state_vk_to_kv(s["s0"][None]),
        mma_dtype=torch.bfloat16,
        a_log=p["A_log"],
        dt_bias=p["dt_bias"],
        safe_gate=True,
        gate_lower_bound=p["lower_bound"],
    )
    out_ref = out_ref_hm[0].permute(1, 0, 2)
    state_ref = _state_kv_to_vk(state_ref_kv)[0]
    scale_out = max(out_ref.float().abs().max().item(), 1.0)
    scale_st = max(state_ref.float().abs().max().item(), 1.0)
    torch.testing.assert_close(ref_engine.float(), out_ref.float(), rtol=1e-2, atol=1e-2 * scale_out)
    torch.testing.assert_close(ref_state.float(), state_ref.float(), rtol=1e-2, atol=1e-2 * scale_st)

    # 2. Replay under concurrent GPU stream pressure (fresh state pool per replay).
    def run_prefill():
        pool = new_pool([s], [0])
        out = bi_prefill([s], pool, [0], p)
        return {"output": out, "final_state": pool[0]}

    replayed = assert_replays(run_prefill, repeats=4)
    assert_bitwise(replayed, {"output": ref_engine, "final_state": ref_state}, f"prefill h={h} {gate_name}")

    # 3. Prefill partial chunk (n0=19) + single-token decode (19..64) == full prefill bit for bit.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        pool_dec = new_pool([s], [0])
        rows0 = bi_prefill([slice_seq(s, 0, 19)], pool_dec, [0], p)
        rows1 = decode_range(s, pool_dec, 0, p, 19, length)
        assert_bitwise(
            {"output": torch.cat([rows0, rows1], 0), "final_state": pool_dec[0]},
            {"output": ref_engine, "final_state": ref_state},
            f"prefill(19)+decode h={h} {gate_name}",
        )
    kda_deprecations = [w for w in caught if "linear_attention/batch_invariant" in (w.filename or "")]
    assert not kda_deprecations, [str(w.message) for w in kda_deprecations]

    # 4. Golden baseline check for canonical H=16 steep & long paths.
    if h == 16:
        assert_golden(
            f"bi_recurrent_kda_fwd_bf16_h{h}_{gate_name}",
            {
                "q": s["q"],
                "k": s["k"],
                "v": s["v"],
                "g": s["g"],
                "beta": s["beta"],
                "s0": s["s0"],
                "A_log": p["A_log"],
                "dt_bias": p["dt_bias"],
            },
            {"output": replayed["output"], "final_state": replayed["final_state"]},
            baseline_dir=GOLDENS_DIR,
        )


@pytest.mark.L0
def test_batch_split_reorder_duplicate_and_neighbor_mutation_invariance():
    """Packed ragged prefill and mixed-phase decode are invariant to batch order, slots, and neighbor values."""
    _skip_if_unsupported_device()
    h = 16
    p = make_params(h, seed=310)
    n0_list = [1, 15, 16, 17, 37, 64]
    scattered = [9, 2, 5, 0, 7, 3]
    seqs = [make_seq(120, h, seed=320 + i, gate_offset=(-6.0 if i % 2 else 0.0)) for i in range(len(n0_list))]
    refs = [one_shot_engine(s, p) for s in seqs]

    pool = new_pool(seqs, scattered)
    pre = bi_prefill([slice_seq(s, 0, n0) for s, n0 in zip(seqs, n0_list, strict=True)], pool, scattered, p)
    off = 0
    for i, (n0, (ref_out, _)) in enumerate(zip(n0_list, refs, strict=True)):
        assert_bitwise({"output": pre[off : off + n0]}, {"output": ref_out[:n0]}, f"packed prefill {i}")
        off += n0

    steps = 24
    decoded = []
    for t in range(steps):
        decoded.append(
            bi_decode(
                gather_tokens(seqs, [n0 + t for n0 in n0_list]),
                pool,
                scattered,
                p,
                packed=(t % 2 == 0),
            )
        )
    decoded_stack = torch.stack(decoded, dim=1)  # [B, steps, H, D]
    for i, (n0, (ref_out, _)) in enumerate(zip(n0_list, refs, strict=True)):
        assert_bitwise({"output": decoded_stack[i]}, {"output": ref_out[n0 : n0 + steps]}, f"batched decode {i}")
        boundary = bi_spec.boundary(n0 + steps)
        _, expected_boundary = one_shot_engine(seqs[i], p, boundary)
        assert_bitwise({"state": pool[scattered[i]]}, {"state": expected_boundary}, f"boundary state {i}")

    # Reordered batch with mutated neighbor data still produces bit-identical rows and state for target sequence 3.
    mutated = list(seqs)
    mutated[0] = make_seq(120, h, seed=9999, gate_offset=2.0)
    order = [4, 0, 3, 1]
    sub_seqs = [mutated[i] for i in order]
    sub_n0 = [n0_list[i] for i in order]
    sub_slots = [1, 6, 4, 2]
    pool_reord = new_pool(sub_seqs, sub_slots)
    pre_reord = bi_prefill([slice_seq(s, 0, n0) for s, n0 in zip(sub_seqs, sub_n0, strict=True)], pool_reord, sub_slots, p)
    target_pos = sum(sub_n0[:2])
    assert_bitwise(
        {"output": pre_reord[target_pos : target_pos + 17]},
        {"output": refs[3][0][:17]},
        "reordered prefill with mutated neighbor",
    )
    dec_reord = torch.stack(
        [bi_decode(gather_tokens(sub_seqs, [n0 + t for n0 in sub_n0]), pool_reord, sub_slots, p) for t in range(steps)],
        dim=1,
    )
    assert_bitwise({"output": dec_reord[2]}, {"output": refs[3][0][17 : 17 + steps]}, "reordered decode with mutated neighbor")


@pytest.mark.L0
def test_chunked_prefill_and_multi_token_extend_invariance():
    """Chunked prefill (cut at multiples of 16) and multi-token open-chunk extend (<32 and >=32) match one-shot."""
    _skip_if_unsupported_device()
    h = 16
    p = make_params(h, seed=410)
    s = make_seq(160, h, seed=420, gate_offset=-1.5)
    ref_out, ref_state = one_shot_engine(s, p)

    # Chunked prefill cut at 32, 80, 87 followed by single-token decode to 160
    pool_chk = new_pool([s], [0])
    cuts = [0, 32, 80, 87]
    pieces = [bi_prefill([slice_seq(s, a, b)], pool_chk, [0], p) for a, b in zip(cuts, cuts[1:], strict=False)]
    pieces.append(decode_range(s, pool_chk, 0, p, 87, 160))
    assert_bitwise(
        {"output": torch.cat(pieces, 0), "final_state": pool_chk[0]},
        {"output": ref_out, "final_state": ref_state},
        "chunked prefill + decode",
    )

    # Multi-token extend across both T < 32 (single span launch) and T >= 32 (head + whole + tail)
    n0 = [0, 5, 15, 16, 21]
    slots = [3, 0, 4, 1, 2]
    seqs = [make_seq(140, h, seed=430 + i, gate_offset=(-6.0 if i % 2 else 0.0)) for i in range(len(n0))]
    refs = [one_shot_engine(sq, p)[0] for sq in seqs]
    pool_ext = new_pool(seqs, slots)
    live = [i for i, n in enumerate(n0) if n > 0]
    bi_prefill([slice_seq(seqs[i], 0, n0[i]) for i in live], pool_ext, [slots[i] for i in live], p)
    ids = torch.tensor(slots, dtype=torch.int32, device="cuda")
    pos = list(n0)
    for T in (7, 36):
        stacked = {key: torch.stack([sq[key][q0 : q0 + T] for sq, q0 in zip(seqs, pos, strict=True)], 0) for key in KEYS}
        res_ext = cudnn.ops.kimi_delta_attention_extend_forward(
            stacked["q"],
            stacked["k"],
            stacked["v"],
            stacked["g"],
            stacked["beta"],
            batch_invariant=True,
            A_log=p["A_log"],
            dt_bias=p["dt_bias"],
            initial_state=pool_ext,
            lower_bound=LB,
            ssm_state_indices=ids,
        )
        for i, ref in enumerate(refs):
            assert_bitwise({"output": res_ext["output"][i]}, {"output": ref[pos[i] : pos[i] + T]}, f"extend T={T} seq={i}")
        pos = [q0 + T for q0 in pos]
        dec = bi_decode(gather_tokens(seqs, pos), pool_ext, slots, p)
        for i, ref in enumerate(refs):
            assert_bitwise({"output": dec[i]}, {"output": ref[pos[i]]}, f"post-extend decode T={T} seq={i}")
        pos = [q0 + 1 for q0 in pos]


@pytest.mark.L0
def test_speculative_verify_and_accept_across_chunk_boundaries():
    """Speculative multi-token verify + partial/zero/full accept match single-token decode bit for bit."""
    _skip_if_unsupported_device()
    h = 16
    p = make_params(h, seed=510)
    starts = [0, 3, 13, 15, 16, 29]
    slots = [4, 0, 5, 2, 1, 3]
    n = len(starts)
    true_seqs = [make_seq(120, h, seed=520 + i, gate_offset=(-6.0 if i % 2 else 0.0)) for i in range(n)]
    alt_seqs = [make_seq(120, h, seed=570 + i, gate_offset=0.0) for i in range(n)]

    pool = new_pool(true_seqs, slots)
    twin = new_pool(true_seqs, slots)
    live = [i for i, st in enumerate(starts) if st > 0]
    for target in (pool, twin):
        bi_prefill([slice_seq(true_seqs[i], 0, starts[i]) for i in live], target, [slots[i] for i in live], p)

    ids = torch.tensor(slots, dtype=torch.int32, device="cuda")
    pos = list(starts)
    pending_accept = None

    for r, T in enumerate((6, 16, 5)):
        kept = [(T, 0, 1, 3, T - 1, 2)[(i + r) % 6] for i in range(n)]
        kept = [min(a, T) for a in kept]
        drafts = [
            {key: torch.cat([true_seqs[i][key][pos[i] : pos[i] + kept[i]], alt_seqs[i][key][pos[i] + kept[i] : pos[i] + T]], 0) for key in KEYS}
            for i in range(n)
        ]
        stacked = {key: torch.stack([d[key] for d in drafts], 0) for key in KEYS}
        res_v = cudnn.ops.kimi_delta_attention_forward(
            stacked["q"],
            stacked["k"],
            stacked["v"],
            stacked["g"],
            stacked["beta"],
            batch_invariant=True,
            initial_state=pool,
            ssm_state_indices=ids,
            num_spec_tokens=T - 1,
            num_accepted_tokens=pending_accept,
            **p,
        )
        # Check every draft row against one-shot prefill of true[:pos] + draft
        for i in range(n):
            full_seq = {key: torch.cat([true_seqs[i][key][: pos[i]], drafts[i][key], alt_seqs[i][key][:2]], 0) for key in KEYS}
            full_seq["s0"] = true_seqs[i]["s0"]
            expected_draft, _ = one_shot_engine(full_seq, p)
            assert_bitwise(
                {"output": res_v["output"][i]},
                {"output": expected_draft[pos[i] : pos[i] + T]},
                f"verify round={r} seq={i}",
            )
        # Advance twin by `kept[i]` single-token decode steps
        for t in range(max(kept)):
            active = [i for i in range(n) if t < kept[i]]
            toks = {key: torch.cat([true_seqs[i][key][pos[i] + t : pos[i] + t + 1] for i in active], 0) for key in KEYS}
            bi_decode(toks, twin, [slots[i] for i in active], p)
        pos = [pos[i] + kept[i] for i in range(n)]
        pending_accept = torch.tensor(kept, dtype=torch.int32, device="cuda")

    cudnn.ops.kimi_delta_attention_accept_tokens(pool, pending_accept, ssm_state_indices=ids)
    # After explicit accept, pool and twin must emit identical decode rows and boundary states
    next_dec_pool = bi_decode(gather_tokens(true_seqs, pos), pool, slots, p)
    next_dec_twin = bi_decode(gather_tokens(true_seqs, pos), twin, slots, p)
    assert_bitwise({"output": next_dec_pool, "pool": pool}, {"output": next_dec_twin, "pool": twin}, "settled verify == twin")


@pytest.mark.L0
@pytest.mark.parametrize("ckpt_dtype", [torch.bfloat16, torch.float32])
def test_stateless_forward_and_checkpoints_match_pool(ckpt_dtype: torch.dtype):
    """Stateless forward (initial_state=None) and its 16-token checkpoints match zero-initialized pool calls."""
    _skip_if_unsupported_device()
    h = 12
    p = make_params(h, seed=610)
    lens = [1, 15, 16, 17, 33, 48]
    seqs = [make_seq(L_i, h, seed=620 + i, gate_offset=-1.0) for i, L_i in enumerate(lens)]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int64, device="cuda")
    cat = {key: torch.cat([s[key] for s in seqs], 0)[None] for key in KEYS}
    total_ckpts = sum(-(-L_i // bi_spec.CHUNK) for L_i in lens)
    ckpt_buf = torch.empty(total_ckpts, h, D, D, dtype=ckpt_dtype, device="cuda")

    def run_stateless():
        raw = cudnn.ops.kimi_delta_attention_forward(
            cat["q"],
            cat["k"],
            cat["v"],
            cat["g"],
            cat["beta"],
            batch_invariant=True,
            cu_seqlens=cu,
            checkpoint_every_n_tokens=16,
            state_checkpoints=ckpt_buf.clone(),
            **p,
        )
        assert raw["final_state"] is None
        return {"output": raw["output"], "state_checkpoints": raw["state_checkpoints"]}

    res = assert_replays(run_stateless, repeats=3)
    out_pieces = list(res["output"][0].split(lens))
    ckpt_off = 0
    for i, (s, L_i, got_rows) in enumerate(zip(seqs, lens, out_pieces, strict=True)):
        pool_zero = torch.zeros(1, h, D, D, dtype=torch.float32, device="cuda")
        if L_i == 1:
            ref_rows = bi_decode(token_at(s, 0), pool_zero, [0], p)
        else:
            ref_rows = bi_prefill([s], pool_zero, [0], p)
        assert_bitwise({"output": got_rows}, {"output": ref_rows}, f"stateless seq {i} len={L_i}")

        n_ck = -(-L_i // bi_spec.CHUNK)
        seq_ckpts = res["state_checkpoints"][ckpt_off : ckpt_off + n_ck]
        # Chunk 0 checkpoint is the zero initial state
        assert_bitwise({"ck0": seq_ckpts[0]}, {"ck0": torch.zeros(h, D, D, dtype=ckpt_dtype, device="cuda")}, f"ckpt 0 seq {i}")
        for c in range(1, n_ck):
            s_zero = dict(s, s0=torch.zeros_like(s["s0"]))
            _, boundary_st = one_shot_engine(s_zero, p, c * bi_spec.CHUNK)
            expected_ck = boundary_st if ckpt_dtype == torch.float32 else boundary_st.to(torch.bfloat16)
            assert_bitwise({"ck": seq_ckpts[c]}, {"ck": expected_ck}, f"ckpt {c} seq {i}")
        ckpt_off += n_ck

    if ckpt_dtype == torch.float32:
        assert_golden(
            "bi_recurrent_kda_stateless_ckpt_fp32_h12",
            {"q": cat["q"], "k": cat["k"], "v": cat["v"], "g": cat["g"], "beta": cat["beta"], "cu": cu},
            {"output": res["output"], "state_checkpoints": res["state_checkpoints"]},
            baseline_dir=GOLDENS_DIR,
        )


@pytest.mark.L0
@pytest.mark.parametrize("lens", [(16, 32), (15, 17), (33, 7), (401, 409)])
def test_host_metadata_prefill_and_decode(lens):
    """Host, mixed and conflicting metadata agree with the device-only reference, including the next step."""
    _skip_if_unsupported_device()
    h = 16
    p = make_params(h)
    slots = [3, 1]
    seqs = [make_seq(n + 1, h, 901 + i) for i, n in enumerate(lens)]
    pieces = [slice_seq(s, 0, n) for s, n in zip(seqs, lens, strict=True)]
    args = [torch.cat([s[key] for s in pieces])[None] for key in KEYS]
    tokens = gather_tokens(seqs, lens)
    decode = [tokens[key][None] for key in KEYS]
    ref_pool = new_pool(seqs, slots)
    ref = bi_prefill(pieces, ref_pool, slots, p)
    boundary = ref_pool.clone()
    step = bi_decode(tokens, ref_pool, slots, p)
    expected = {"rows": ref, "boundary": boundary, "step": step, "pool": ref_pool}
    stale = dict(cu_seqlens=torch.tensor([0, 1, 2], device="cuda"), ssm_state_indices=torch.tensor([0, 0], dtype=torch.int32, device="cuda"))
    offsets = (0, lens[0], sum(lens))
    op = cudnn.ops.kimi_delta_attention_forward

    # Mixed prefill still reads one device array on the host, so only guard the all-host cases against synchronization.
    for metadata in (
        dict(cu_seqlens_host=offsets, ssm_state_indices=torch.tensor(slots, dtype=torch.int32, device="cuda")),
        dict(cu_seqlens=torch.tensor(offsets, dtype=torch.int64, device="cuda"), ssm_state_indices_host=slots),
    ):
        pool = new_pool(seqs, slots)
        got = op(*args, batch_invariant=True, initial_state=pool, output_final_state=True, **p, **metadata)
        assert got["final_state"] is pool
        after_prefill = pool.clone()
        row = bi_decode(tokens, pool, slots, p)
        assert_bitwise({"rows": got["output"][0], "boundary": after_prefill, "step": row, "pool": pool}, expected, ", ".join(metadata))

    for extra in ({}, stale):
        pool = new_pool(seqs, slots)
        kw = dict(
            batch_invariant=True, initial_state=pool, output_final_state=True, ssm_state_indices_host=torch.tensor(slots, dtype=torch.int32), **p, **extra
        )
        # Warm the entry and its kernels before checking for any device-to-host wait.
        op(*args, cu_seqlens_host=offsets, **kw)
        pool.copy_(new_pool(seqs, slots))
        prev = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            got = op(*args, cu_seqlens_host=torch.tensor(offsets, dtype=torch.int64, device="cpu"), **kw)
            after_prefill = pool.clone()
            row = op(*decode, cu_seqlens_host=[0, 1, 2], **kw)
        finally:
            torch.cuda.set_sync_debug_mode(prev)
        assert got["final_state"] is pool and row["final_state"] is pool
        assert_bitwise(
            {"rows": got["output"][0], "boundary": after_prefill, "step": row["output"][0], "pool": pool},
            expected,
        )


@pytest.mark.L0
def test_host_metadata_default_slots_and_batched_inputs():
    _skip_if_unsupported_device()
    p = make_params(16)
    seqs = [make_seq(16, 16, 912 + i) for i in range(2)]
    op = cudnn.ops.kimi_delta_attention_forward
    for slots in ([0, 1], [2, 0]):
        ref_pool = new_pool(seqs, slots)
        ref = bi_prefill(seqs, ref_pool, slots, p)
        pool = new_pool(seqs, slots)
        if slots == [0, 1]:
            args = [torch.cat([s[k] for s in seqs])[None] for k in KEYS]
            kw = dict(cu_seqlens_host=[0, 16, 32])
        else:
            args = [torch.stack([s[k] for s in seqs]) for k in KEYS]
            kw = dict(ssm_state_indices_host=slots)
        prev = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            out = op(*args, initial_state=pool, batch_invariant=True, **kw, **p)
        finally:
            torch.cuda.set_sync_debug_mode(prev)
        assert_bitwise({"rows": out["output"].reshape_as(ref), "pool": pool}, {"rows": ref, "pool": ref_pool})


@pytest.mark.L0
def test_host_metadata_validation_before_pool_update():
    _skip_if_unsupported_device()
    p = make_params(16)
    seq = make_seq(4, 16, 925)
    pool = new_pool([seq], [0])
    before = pool.clone()
    args = [seq[key][None] for key in KEYS]
    op = cudnn.ops.kimi_delta_attention_forward
    cu = torch.tensor([0, 2, 4], dtype=torch.int64, device="cuda")
    kw = dict(batch_invariant=True, cu_seqlens=cu, **p)
    for bad in ([0, 4], [0, 2, 3], [0, 4, 4], [False, 2, 4], [0, 2.0, 4], cu, torch.tensor([[0, 2, 4]]), torch.tensor([0, 2, 4], dtype=torch.int16)):
        with pytest.raises(ValueError, match="cu_seqlens"):
            op(*args, initial_state=pool, cu_seqlens_host=bad, **kw)
    for bad in ([0], [1, 1], [-1, 0], [0, len(pool)], [0, True], cu[:2]):
        with pytest.raises(ValueError, match="ssm_state_indices"):
            op(*args, initial_state=pool, ssm_state_indices_host=bad, **kw)
    with pytest.raises(ValueError, match="ssm_state_indices"):
        op(*args, initial_state=pool, ssm_state_indices=cu[:1], ssm_state_indices_host=[0, 1], **kw)
    for state in (dict(initial_state=None), dict(initial_state=pool, num_spec_tokens=1)):
        with pytest.raises(ValueError, match="ssm_state_indices_host"):
            op(*args, ssm_state_indices_host=[0, 1], **state, **kw)
        with pytest.raises(ValueError, match="cu_seqlens_host"):
            op(*args, cu_seqlens_host=[0, 2, 4], batch_invariant=True, **state, **p)
    assert_bitwise({"pool": pool}, {"pool": before})

    # A paired offset hint is never inspected by stateless or speculative calls.
    def run(spec, **extra):
        state = dict(initial_state=before.clone(), num_spec_tokens=1) if spec else {}
        return op(*args, **state, **kw, **extra)["output"]

    for spec in (False, True):
        assert_bitwise({"rows": run(spec, cu_seqlens_host=[-1])}, {"rows": run(spec)})


@pytest.mark.L0
def test_cuda_graph_capture_no_sync_no_alloc_and_side_stream_ordering():
    """Decode, extend (T < 32), and verify capture without host sync or allocations, and reset graph cleanly."""
    _skip_if_unsupported_device()
    h = 16
    p = make_params(h, seed=710)
    seqs = [make_seq(80, h, seed=720 + i) for i in range(3)]
    refs = [one_shot_engine(s, p)[0] for s in seqs]

    # Allocate pool on a side stream parked behind a delay kernel, then run decode on default stream (Rule 5 init_order).
    side = torch.cuda.Stream()
    pool = new_pool(seqs, [0, 1, 2])
    torch.cuda.synchronize()
    with torch.cuda.stream(side):
        if hasattr(torch.cuda, "_sleep"):
            torch.cuda._sleep(50_000_000)
        ep = bi_pool.get_pool(pool)
        assert ep is not None
    # Launch decode on current stream without explicit wait_stream: init_order orders behind ExactPool side-buffer init.
    row0 = bi_decode(gather_tokens(seqs, [0, 0, 0]), pool, [0, 1, 2], p, packed=False)
    for i in range(3):
        assert_bitwise({"output": row0[i]}, {"output": refs[i][0]}, f"init_order decode {i}")
    torch.cuda.current_stream().wait_stream(side)

    # CUDA Graph capture + replay with sync_debug_mode("error") and zero allocations inside capture/replay.
    ids = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    cu = torch.arange(4, dtype=torch.int64, device="cuda")
    static = {key: t[None].clone() for key, t in gather_tokens(seqs, [1, 1, 1]).items()}
    out_buf = torch.empty_like(static["v"])

    def step(offsets=cu, **metadata):
        return cudnn.ops.kimi_delta_attention_forward(
            static["q"],
            static["k"],
            static["v"],
            static["g"],
            static["beta"],
            batch_invariant=True,
            initial_state=pool,
            ssm_state_indices=ids,
            cu_seqlens=offsets,
            output=out_buf,
            **metadata,
            **p,
        )["output"]

    first = step()
    for i in range(3):
        assert_bitwise({"output": first[0, i]}, {"output": refs[i][1]})

    # Warm step() does zero CUDA allocations and zero host synchronizations
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        tok1 = gather_tokens(seqs, [1, 1, 1])
        for key in KEYS:
            static[key].copy_(tok1[key][None])
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(cap_stream), torch.cuda.graph(graph, stream=cap_stream):
            alloc_cap_before = torch.cuda.memory_stats()["allocation.all.allocated"]
            prev_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                with pytest.raises(ValueError, match="ssm_state_indices_host"):
                    step(ssm_state_indices_host=[2, 1, 0])
                with pytest.raises(ValueError, match="cu_seqlens_host"):
                    step(offsets=None, cu_seqlens_host=[0, 1, 2, 3])
                step(cu_seqlens_host=[-1])
            finally:
                torch.cuda.set_sync_debug_mode(prev_mode)
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_cap_before
        torch.cuda.current_stream().wait_stream(cap_stream)
        torch.cuda.synchronize()
        for pos in range(2, 22):
            tok = gather_tokens(seqs, [pos, pos, pos])
            for key in KEYS:
                static[key].copy_(tok[key][None])
            alloc_replay_before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_replay_before
            torch.cuda.synchronize()
            for i in range(3):
                assert_bitwise({"output": out_buf[0, i]}, {"output": refs[i][pos]}, f"graph pos={pos} seq={i}")
        assert alloc_before >= 0
    finally:
        graph.reset()

    # 2. CUDA Graph capture + replay of multi-token extend (T = 6 < 32, default slots)
    ext_T = 6
    ext_pool = torch.stack([s["s0"] for s in seqs], 0).contiguous()
    ext_static = {key: torch.stack([s[key][:ext_T] for s in seqs], 0).contiguous() for key in KEYS}

    def run_extend():
        return cudnn.ops.kimi_delta_attention_extend_forward(
            ext_static["q"],
            ext_static["k"],
            ext_static["v"],
            ext_static["g"],
            ext_static["beta"],
            batch_invariant=True,
            initial_state=ext_pool,
            **p,
        )["output"]

    ext_first = run_extend()
    for i in range(3):
        assert_bitwise({"output": ext_first[i]}, {"output": refs[i][:ext_T]}, f"extend eager {i}")

    ext_graph = torch.cuda.CUDAGraph()
    try:
        cap_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap_stream), torch.cuda.graph(ext_graph, stream=cap_stream):
            prev_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                ext_out = run_extend()
            finally:
                torch.cuda.set_sync_debug_mode(prev_mode)
        torch.cuda.current_stream().wait_stream(cap_stream)
        torch.cuda.synchronize()
        for r in range(1, 6):
            start = r * ext_T
            for key in KEYS:
                ext_static[key].copy_(torch.stack([s[key][start : start + ext_T] for s in seqs], 0))
            ext_graph.replay()
            torch.cuda.synchronize()
            for i in range(3):
                assert_bitwise({"output": ext_out[i]}, {"output": refs[i][start : start + ext_T]}, f"extend graph r={r} seq={i}")
    finally:
        ext_graph.reset()

    # 3. CUDA Graph capture + replay of speculative verify (T = 5) + accept
    ver_T = 5
    ver_pool = torch.stack([s["s0"] for s in seqs], 0).contiguous()
    ver_ids = torch.arange(3, dtype=torch.int32, device="cuda")
    ver_static = {key: torch.stack([s[key][:ver_T] for s in seqs], 0).contiguous() for key in KEYS}
    ver_accepted = torch.full((3,), ver_T, dtype=torch.int32, device="cuda")
    ver_out = torch.empty_like(ver_static["v"])

    def run_verify():
        return cudnn.ops.kimi_delta_attention_verify_forward(
            ver_static["q"],
            ver_static["k"],
            ver_static["v"],
            ver_static["g"],
            ver_static["beta"],
            batch_invariant=True,
            initial_state=ver_pool,
            ssm_state_indices=ver_ids,
            num_accepted_tokens=ver_accepted,
            output=ver_out,
            **p,
        )["output"]

    run_verify()
    for i in range(3):
        assert_bitwise({"output": ver_out[i]}, {"output": refs[i][:ver_T]}, f"verify eager {i}")

    ver_graph = torch.cuda.CUDAGraph()
    try:
        cap_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap_stream), torch.cuda.graph(ver_graph, stream=cap_stream):
            alloc_ver_before = torch.cuda.memory_stats()["allocation.all.allocated"]
            prev_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                run_verify()
            finally:
                torch.cuda.set_sync_debug_mode(prev_mode)
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_ver_before
        torch.cuda.current_stream().wait_stream(cap_stream)
        torch.cuda.synchronize()

        ver_pos = [0, 0, 0]
        for r, kept_step in enumerate(([2, 5, 0], [4, 3, 5], [5, 1, 3])):
            ver_accepted.copy_(torch.tensor(kept_step, dtype=torch.int32, device="cuda"))
            ver_pos = [ver_pos[i] + kept_step[i] for i in range(3)]
            for key in KEYS:
                ver_static[key].copy_(torch.stack([seqs[i][key][ver_pos[i] : ver_pos[i] + ver_T] for i in range(3)], 0))
            ver_graph.replay()
            torch.cuda.synchronize()
            for i in range(3):
                assert_bitwise({"output": ver_out[i]}, {"output": refs[i][ver_pos[i] : ver_pos[i] + ver_T]}, f"verify graph r={r} seq={i}")
    finally:
        ver_graph.reset()


@pytest.mark.L0
def test_slot_stamp_replacement_explicit_reset_and_validation_errors():
    """Slot stamp detects replaced boundary states, explicit reset clears short-sequence open chunks, bad inputs raise."""
    _skip_if_unsupported_device()
    h = 16
    p = make_params(h, seed=810)
    old = make_seq(30, h, seed=820)
    new = make_seq(40, h, seed=821, gate_offset=-6.0)
    ref_new, _ = one_shot_engine(new, p)

    # 1. Stamp detects caller state replacement
    pool = new_pool([old], [0])
    bi_prefill([slice_seq(old, 0, 21)], pool, [0], p)
    pool[0].copy_(new["s0"])
    got_stamp = decode_range(new, pool, 0, p, 0, 35)
    assert_bitwise({"output": got_stamp}, {"output": ref_new[:35]}, "stamp state replacement")

    # 2. Explicit reset after short (<16) request with identical initial state
    new_same_s0 = dict(new, s0=old["s0"].clone())
    ref_same, _ = one_shot_engine(new_same_s0, p)
    pool_short = new_pool([old], [0])
    decode_range(old, pool_short, 0, p, 0, 7)
    cudnn.ops.kimi_delta_attention_reset_state(pool_short, torch.zeros(1, dtype=torch.int32, device="cuda"))
    got_reset = decode_range(new_same_s0, pool_short, 0, p, 0, 35)
    assert_bitwise({"output": got_reset}, {"output": ref_same[:35]}, "explicit slot reset")

    # 3. Out-of-range decode slot yields NaN without corrupting neighbors or out-of-bounds memory
    big = torch.zeros(6, h, D, D, dtype=torch.float32, device="cuda")
    sub_pool = big[:4]
    sub_pool[0].copy_(new["s0"])
    rows_oob = bi_decode(gather_tokens([new, old], [0, 0]), sub_pool, [0, 99], p)
    assert_bitwise({"output": rows_oob[0]}, {"output": ref_new[0]})
    assert bool(rows_oob[1].isnan().all()) and not bool(big[4:].any())

    # 4. Empty (0-slot) state pool rejected across all stateful entry points
    empty_pool = torch.empty(0, h, D, D, dtype=torch.float32, device="cuda")
    tok = token_at(new, 0)
    args = tuple(tok[k][None] for k in KEYS)
    cu = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="no slot"):
        cudnn.ops.kimi_delta_attention_reset_state(empty_pool)
    with pytest.raises(ValueError, match="no slot"):
        cudnn.ops.kimi_delta_attention_accept_tokens(empty_pool, None)
    with pytest.raises(ValueError, match="no slot"):
        cudnn.ops.kimi_delta_attention_forward(
            *args, batch_invariant=True, initial_state=empty_pool, ssm_state_indices=torch.tensor([-1], dtype=torch.int32, device="cuda"), **p
        )
    with pytest.raises(ValueError, match="no slot"):
        cudnn.ops.kimi_delta_attention_extend_forward(
            *args, batch_invariant=True, initial_state=empty_pool, ssm_state_indices=torch.tensor([-1], dtype=torch.int32, device="cuda"), **p
        )
    with pytest.raises(ValueError, match="no slot"):
        cudnn.ops.kimi_delta_attention_verify_forward(
            *args, batch_invariant=True, initial_state=empty_pool, ssm_state_indices=torch.tensor([-1], dtype=torch.int32, device="cuda"), **p
        )

    # 5. Neutral num_spec_tokens=False / 0 / int-subclass(0) and num_accepted_tokens=False / 0 match plain decode
    class Zero(int):
        pass

    for neutral_kw in (
        dict(num_spec_tokens=False),
        dict(num_spec_tokens=0),
        dict(num_spec_tokens=Zero(0)),
        dict(num_accepted_tokens=False),
        dict(num_spec_tokens=0, num_accepted_tokens=0),
    ):
        p_n = new_pool([new], [0])
        out_n, _ = cudnn.ops.kimi_delta_attention_forward(*args, batch_invariant=True, initial_state=p_n, **p, **neutral_kw)
        assert_bitwise({"output": out_n[0, 0]}, {"output": ref_new[0]}, f"neutral {neutral_kw}")

    # 6. Validation errors leave caller pool untouched
    before = sub_pool.clone()
    for bad_kw in (
        dict(lower_bound=None),
        dict(lower_bound=0.0),
        dict(use_qk_l2norm_in_kernel=False),
        dict(use_gate_in_kernel=False),
        dict(beta_is_logit=False),
        dict(A_log=None),
        dict(initial_state=sub_pool.to(torch.bfloat16)),
        dict(ssm_state_indices=torch.zeros(1, dtype=torch.int64, device="cuda")),
        dict(checkpoint_every_n_tokens=16),
        dict(num_spec_tokens=True),
        dict(num_spec_tokens=-1),
        dict(num_accepted_tokens=torch.ones(1, dtype=torch.int32, device="cuda")),
        dict(dt_bias=p["dt_bias"].t().contiguous()),
    ):
        call_kw = dict(initial_state=sub_pool, cu_seqlens=cu, **p)
        call_kw.update(bad_kw)
        with pytest.raises((ValueError, TypeError)):
            cudnn.ops.kimi_delta_attention_forward(*args, batch_invariant=True, **call_kw)
    for entry in (cudnn.ops.kimi_delta_attention_forward, cudnn.ops.kimi_delta_attention_extend_forward, cudnn.ops.kimi_delta_attention_verify_forward):
        with pytest.raises(ValueError, match="batch_invariant=True"):
            entry(*args, initial_state=sub_pool, **p)
    assert_bitwise({"pool": sub_pool}, {"pool": before}, "validation preserves pool")

    # Swapped-axis dt_bias [128, H] with H != 128 rejected on extend and verify as well
    bad_dt = p["dt_bias"].t().contiguous()
    assert tuple(bad_dt.shape) == (D, h) and bad_dt.numel() == h * D
    bad_p = dict(A_log=p["A_log"], dt_bias=bad_dt, lower_bound=LB)
    with pytest.raises(ValueError, match="dt_bias"):
        cudnn.ops.kimi_delta_attention_extend_forward(*args, batch_invariant=True, initial_state=sub_pool, **bad_p)
    with pytest.raises(ValueError, match="dt_bias"):
        cudnn.ops.kimi_delta_attention_verify_forward(*args, batch_invariant=True, initial_state=sub_pool, **bad_p)
    flat_p = dict(A_log=p["A_log"], dt_bias=p["dt_bias"].reshape(h * D).contiguous(), lower_bound=LB)
    p_flat = new_pool([new], [0])
    out_flat, _ = cudnn.ops.kimi_delta_attention_forward(*args, batch_invariant=True, initial_state=p_flat, **flat_p)
    assert_bitwise({"output": out_flat[0, 0]}, {"output": ref_new[0]}, "1D dt_bias [H * 128] matches [H, 128]")

    # Pool cleanup on GC
    tmp_pool = torch.zeros(2, h, D, D, dtype=torch.float32, device="cuda")
    key = bi_pool.pool_key(tmp_pool)
    cudnn.ops.kimi_delta_attention_reset_state(tmp_pool)
    assert key in bi_pool._POOLS
    del tmp_pool
    gc.collect()
    assert not any(k[0] == key[0] for k in (*bi_pool._POOLS, *bi_pool._RETIRED))


@pytest.mark.L0
def test_state_pool_version_tracking_and_inference_mode():
    """External kernel writes bump initial_state._version for PyTorch autograd and handle inference tensors cleanly."""
    _skip_if_unsupported_device()
    h = 8
    p = make_params(h, seed=905)
    seq = make_seq(32, h, seed=906, gate_offset=-1.0)
    args16 = tuple(seq[k][None, :16].contiguous() for k in KEYS)
    args1 = tuple(seq[k][None, :1].contiguous() for k in KEYS)
    cu16 = torch.tensor([0, 16], dtype=torch.int64, device="cuda")

    def assert_saved_pool_raises(mutate_fn, label: str) -> None:
        pool = torch.zeros(1, h, D, D, dtype=torch.float32, device="cuda")
        x = torch.ones_like(pool, requires_grad=True)
        loss = (x * pool).sum()
        v0 = pool._version
        mutate_fn(pool)
        assert pool._version > v0, f"{label}: pool._version stayed at {v0}"
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss.backward()

    # 1. Extend (span path, T=16 < 32)
    assert_saved_pool_raises(
        lambda pool: cudnn.ops.kimi_delta_attention_extend_forward(*args16, batch_invariant=True, initial_state=pool, **p),
        "extend_span",
    )
    # 2. Extend (_append path, T=32 >= 2 * CHUNK)
    args32 = tuple(seq[k][None, :32].contiguous() for k in KEYS)
    assert_saved_pool_raises(
        lambda pool: cudnn.ops.kimi_delta_attention_extend_forward(*args32, batch_invariant=True, initial_state=pool, **p),
        "extend_append",
    )
    # 3. Prefill (kimi_delta_attention_forward with initial_state)
    assert_saved_pool_raises(
        lambda pool: cudnn.ops.kimi_delta_attention_forward(*args16, batch_invariant=True, initial_state=pool, cu_seqlens=cu16, **p),
        "prefill",
    )
    # 4. Decode step (single-token step_kernel)
    assert_saved_pool_raises(
        lambda pool: cudnn.ops.kimi_delta_attention_forward(*args1, batch_invariant=True, initial_state=pool, **p),
        "decode_step",
    )
    # 5. Speculative verify + accept/settle rollback
    assert_saved_pool_raises(
        lambda pool: cudnn.ops.kimi_delta_attention_verify_forward(*args16, batch_invariant=True, initial_state=pool, **p),
        "verify",
    )

    def verify_then_settle(pool: torch.Tensor) -> None:
        cudnn.ops.kimi_delta_attention_verify_forward(*args16, batch_invariant=True, initial_state=pool, **p)

    pool_settle = torch.zeros(1, h, D, D, dtype=torch.float32, device="cuda")
    verify_then_settle(pool_settle)
    x_s = torch.ones_like(pool_settle, requires_grad=True)
    loss_s = (x_s * pool_settle).sum()
    v_before_settle = pool_settle._version
    cudnn.ops.kimi_delta_attention_accept_tokens(
        pool_settle,
        torch.zeros(1, dtype=torch.int32, device="cuda"),
    )
    assert pool_settle._version > v_before_settle
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss_s.backward()

    # 6. Pool requiring grad is rejected upfront; inference tensor outside inference_mode is rejected,
    #    and inside torch.inference_mode() all stateful paths succeed cleanly without version-counter errors.
    grad_pool = torch.zeros(1, h, D, D, dtype=torch.float32, device="cuda", requires_grad=True)
    with pytest.raises(ValueError, match="requires grad"):
        cudnn.ops.kimi_delta_attention_extend_forward(*args16, batch_invariant=True, initial_state=grad_pool, **p)

    with torch.inference_mode():
        inf_pool = torch.zeros(1, h, D, D, dtype=torch.float32, device="cuda")
        inf_out = torch.empty(1, 16, h, D, dtype=torch.bfloat16, device="cuda")
    assert inf_pool.is_inference()
    with pytest.raises(ValueError, match="inference tensor"):
        cudnn.ops.kimi_delta_attention_extend_forward(*args16, batch_invariant=True, initial_state=inf_pool, **p)
    with pytest.raises(ValueError, match="inference tensor"):
        cudnn.ops.kimi_delta_attention_forward(*args1, batch_invariant=True, initial_state=inf_pool, **p)

    with torch.inference_mode():
        cudnn.ops.kimi_delta_attention_forward(*args16, batch_invariant=True, initial_state=inf_pool, cu_seqlens=cu16, output=inf_out, **p)
        cudnn.ops.kimi_delta_attention_forward(*args1, batch_invariant=True, initial_state=inf_pool, **p)
        cudnn.ops.kimi_delta_attention_extend_forward(*args16, batch_invariant=True, initial_state=inf_pool, **p)
        cudnn.ops.kimi_delta_attention_verify_forward(*args16, batch_invariant=True, initial_state=inf_pool, output=inf_out, **p)
        cudnn.ops.kimi_delta_attention_accept_tokens(
            inf_pool,
            torch.tensor([4], dtype=torch.int32, device="cuda"),
        )


@pytest.mark.L0
def test_flashinfer_recurrent_kda_parity():
    """When FlashInfer is installed with batch_invariant recurrent_kda, outputs and states match bit for bit."""
    _skip_if_unsupported_device()
    fi_kda = pytest.importorskip("flashinfer.kda")
    if "batch_invariant" not in importlib.import_module("inspect").signature(fi_kda.recurrent_kda).parameters:
        pytest.skip("installed FlashInfer lacks recurrent_kda(batch_invariant=True)")

    h = 16
    p = make_params(h, seed=910)
    s = make_seq(53, h, seed=920, gate_offset=-1.0)
    cu = torch.tensor([0, 37], dtype=torch.int64, device="cuda")

    pool_fe = new_pool([s], [0])
    pool_fi = new_pool([s], [0])

    out_fe, _ = cudnn.ops.kimi_delta_attention_forward(
        *(s[k][None, :37] for k in KEYS),
        batch_invariant=True,
        initial_state=pool_fe,
        output_final_state=True,
        cu_seqlens=cu,
        **p,
    )
    out_fi, _ = fi_kda.recurrent_kda(
        *(s[k][None, :37] for k in KEYS),
        initial_state=pool_fi,
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        beta_is_logit=True,
        batch_invariant=True,
        **p,
    )
    assert_bitwise({"output": out_fe, "pool": pool_fe}, {"output": out_fi, "pool": pool_fi}, "FlashInfer prefill parity")

    for pos in range(37, 53):
        d_fe, _ = cudnn.ops.kimi_delta_attention_forward(
            *(s[k][None, pos : pos + 1] for k in KEYS),
            batch_invariant=True,
            initial_state=pool_fe,
            **p,
        )
        d_fi, _ = fi_kda.recurrent_kda(
            *(s[k][None, pos : pos + 1] for k in KEYS),
            initial_state=pool_fi,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            beta_is_logit=True,
            batch_invariant=True,
            **p,
        )
        assert_bitwise({"output": d_fe}, {"output": d_fi}, f"FlashInfer decode parity pos={pos}")
    assert_bitwise({"pool": pool_fe}, {"pool": pool_fi}, "FlashInfer final boundary state parity")


@pytest.mark.L0
@pytest.mark.gpu_exclusive(own_device=True)
def test_prefill_and_span_warm_stress_stage_refill():
    """Warm stress (3,000 + 3,000 launches) on refilled SMEM stages of prefill (8-stage raw, 2-stage decay/pairwise) and span."""
    _skip_if_unsupported_device()
    from warm_stress import StressCase, assert_warm_stress, build_launchers

    build_launchers()
    sm_count = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count

    # 1. Prefill engine kernel: 160 tokens = 10 chunks -> refills 8-deep raw ring + 2-deep decay/pairwise rings.
    h = 16
    b = max((2 * sm_count + h - 1) // h, 20)
    t_len = 160
    p = make_params(h, seed=940)
    seqs = [make_seq(t_len, h, seed=950 + i, gate_offset=-1.0) for i in range(b)]
    q_b = torch.stack([s["q"] for s in seqs], 0).contiguous()
    k_b = torch.stack([s["k"] for s in seqs], 0).contiguous()
    v_b = torch.stack([s["v"] for s in seqs], 0).contiguous()
    g_b = torch.stack([s["g"] for s in seqs], 0).contiguous()
    beta_b = torch.stack([s["beta"] for s in seqs], 0).contiguous()
    s0_b = torch.stack([s["s0"] for s in seqs], 0).contiguous()
    pool_b = s0_b.clone()
    out_b = torch.empty_like(v_b)

    # Independent per-sequence byte reference via single-token decode
    ref_rows, ref_states = [], []
    for i in range(b):
        pl = new_pool([seqs[i]], [0])
        ref_rows.append(decode_range(seqs[i], pl, 0, p, 0, t_len))
        ref_states.append(pl[0].clone())
    ref_out_b = torch.stack(ref_rows, 0).contiguous()
    ref_st_b = torch.stack(ref_states, 0).contiguous()

    def launch_prefill():
        # Copy s0_b inside launch because warm_stress._prepare fills every listed output
        # (including in-place `pool_b`) with SENTINEL_BYTE after `reset()`.
        pool_b.copy_(s0_b)
        cudnn.ops.kimi_delta_attention_forward(
            q_b,
            k_b,
            v_b,
            g_b,
            beta_b,
            batch_invariant=True,
            initial_state=pool_b,
            output=out_b,
            **p,
        )

    launch_prefill()
    torch.cuda.synchronize()

    assert_warm_stress(
        StressCase(
            name="bi_recurrent_kda_prefill_bt16",
            launch=launch_prefill,
            outputs={"output": out_b, "final_state": pool_b},
            thread_blocks=b * h,
            refills_per_launch=t_len // bi_spec.CHUNK - 2,
            reference={"output": ref_out_b, "final_state": ref_st_b},
        )
    )

    # 2. Multi-token span kernel (`_span_kernel`): 24 tokens = 2 chunks -> refills 2-slot cp.async token ring 22 times
    #    and crosses a 16-token boundary (reloading S_SM / L_SM). 4 blocks/SM (`min_blocks_per_mp=4`).
    t_span = 24
    q_sp = q_b[:, :t_span].contiguous()
    k_sp = k_b[:, :t_span].contiguous()
    v_sp = v_b[:, :t_span].contiguous()
    g_sp = g_b[:, :t_span].contiguous()
    beta_sp = beta_b[:, :t_span].contiguous()
    ref_out_sp = ref_out_b[:, :t_span].contiguous()
    ref_st_sp = torch.stack([one_shot_engine(seqs[i], p, bi_spec.CHUNK)[1] for i in range(b)], 0).contiguous()
    pool_sp = s0_b.clone()
    ep_sp = bi_pool.get_pool(pool_sp)
    packed_sp = (
        q_sp.view(b * t_span, h, D),
        k_sp.view(b * t_span, h, D),
        v_sp.view(b * t_span, h, D),
        g_sp.view(b * t_span, h, D),
        beta_sp.view(b * t_span, h),
    )
    slots_sp = torch.arange(b, dtype=torch.int32, device="cuda")
    out_sp = torch.empty_like(v_sp)

    def launch_span():
        pool_sp.copy_(s0_b)
        ep_sp.cnt.fill_(-1)
        ep_sp.span(
            pool_sp,
            slots_sp,
            packed_sp,
            out_sp.view(b * t_span, h, D),
            p["A_log"],
            p["dt_bias"],
            LB,
            D**-0.5,
            stride=t_span,
            checked=False,
        )

    launch_span()
    torch.cuda.synchronize()

    assert_warm_stress(
        StressCase(
            name="bi_recurrent_kda_span",
            launch=launch_span,
            outputs={"output": out_sp, "final_state": pool_sp},
            thread_blocks=b * h,
            refills_per_launch=t_span - 2,
            reference={"output": ref_out_sp, "final_state": ref_st_sp},
        )
    )


# ---------------------------------------------------------------------------
# L1 Larger Sweeps (4096-token decode/prefill & head-count independence)
# ---------------------------------------------------------------------------


@pytest.mark.L1
@pytest.mark.parametrize("h", [6, 12, 32, 96])
def test_long_sequence_and_head_count_invariance(h: int):
    _skip_if_unsupported_device()
    length = 1024 if h == 96 else 4096
    p = make_params(h, seed=1010 + h)
    s = make_seq(length, h, seed=1020 + h, gate_offset=-2.0)
    ref_out, ref_state = one_shot_engine(s, p)

    pool = new_pool([s], [0])
    n0 = length - 35
    pre = bi_prefill([slice_seq(s, 0, n0)], pool, [0], p)
    tail = decode_range(s, pool, 0, p, n0, length)
    assert_bitwise(
        {"output": torch.cat([pre, tail], 0), "final_state": pool[0]},
        {"output": ref_out, "final_state": ref_state},
        f"L1 long sequence h={h} len={length}",
    )

    # Head-slice invariance: last head run alone as H=1 matches slice [:, h-1:h] bit for bit
    one_seq = {k: s[k][:128, h - 1 : h].contiguous() for k in KEYS}
    one_seq["s0"] = s["s0"][h - 1 : h].contiguous()
    one_p = dict(A_log=p["A_log"][h - 1 : h].contiguous(), dt_bias=p["dt_bias"][h - 1 : h].contiguous(), lower_bound=LB)
    one_out, one_st = one_shot_engine(one_seq, one_p)
    sub128_out, sub128_st = one_shot_engine(s, p, 128)
    assert_bitwise(
        {"output": one_out[:, 0], "state": one_st[0]},
        {"output": sub128_out[:, h - 1], "state": sub128_st[h - 1]},
        f"head independence h={h}",
    )
