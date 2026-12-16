# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Argument contract of ``cudnn.ops.msa``: what each public entry accepts and rejects before any kernel runs."""

import pytest
import torch

import cudnn
from cudnn.ops import msa

pytestmark = pytest.mark.L0

DEVICE = "cuda"
TQ, HQ, HKV, TOP_K = 256, 16, 1, 16


def _offsets(*values):
    return torch.tensor(values, dtype=torch.int32, device=DEVICE)


def _attention_args():
    return dict(
        q=torch.zeros(TQ, HQ, 128, dtype=torch.bfloat16, device=DEVICE),
        k=torch.zeros(TQ, HKV, 128, dtype=torch.bfloat16, device=DEVICE),
        v=torch.zeros(TQ, HKV, 128, dtype=torch.bfloat16, device=DEVICE),
        block_ids=torch.zeros(HKV, TQ, TOP_K, dtype=torch.int32, device=DEVICE),
        cu_seqlens_q=_offsets(0, TQ),
        cu_seqlens_k=_offsets(0, TQ),
    )


_METADATA_ARGS = ("block_ids", "cu_seqlens_q", "cu_seqlens_k")


def _metadata_args(args=None):
    args = _attention_args() if args is None else args
    return {name: args[name] for name in _METADATA_ARGS}


def _metadata(**kwargs):
    return msa.SparseAttentionMetadata(kwargs.pop("block_ids"), kwargs.pop("cu_seqlens_q"), kwargs.pop("cu_seqlens_k"), **kwargs)


def _aliasing(tensor, shape, dtype):
    """A ``shape`` x ``dtype`` view of the first bytes of ``tensor``."""
    return tensor.view(-1).view(dtype)[: torch.Size(shape).numel()].view(shape)


def _misaligned(shape, dtype):
    numel = shape[0] * shape[1] * shape[2]
    return torch.zeros(numel + 8, dtype=dtype, device=DEVICE)[1 : 1 + numel].view(shape)


def _heads(num_q_heads, num_kv_heads):
    return dict(
        q=torch.zeros(TQ, num_q_heads, 128, dtype=torch.bfloat16, device=DEVICE),
        k=torch.zeros(TQ, num_kv_heads, 128, dtype=torch.bfloat16, device=DEVICE),
        v=torch.zeros(TQ, num_kv_heads, 128, dtype=torch.bfloat16, device=DEVICE),
        block_ids=torch.zeros(num_kv_heads, TQ, TOP_K, dtype=torch.int32, device=DEVICE),
    )


def test_family_exports_resolve():
    assert cudnn.ops.msa is msa
    for name in msa.__all__:
        assert getattr(msa, name) is not None


def test_metadata_keeps_its_arguments():
    metadata = _metadata(**_metadata_args())
    assert metadata.top_k == TOP_K
    assert metadata.block_size == 128
    assert metadata.fragment_indices is None


def test_metadata_binds_per_head_strided_block_ids():
    """Each KV head's [Tq, 16] rows must be dense; the KV-head stride is free."""
    args = _metadata_args()
    buffer = torch.zeros(4, TQ + 3, TOP_K, dtype=torch.int32, device=DEVICE)
    args["block_ids"] = buffer[:, :TQ]
    metadata = _metadata(**args)
    assert metadata.block_ids.shape == (4, TQ, TOP_K)


@pytest.mark.parametrize(
    "override, error, match",
    [
        pytest.param(lambda a: dict(block_ids=a["block_ids"].long()), ValueError, "block_ids must be int32", id="block_ids_int64"),
        pytest.param(lambda a: dict(block_ids=a["block_ids"].cpu()), ValueError, "block_ids must be a CUDA tensor", id="block_ids_cpu"),
        pytest.param(lambda a: dict(block_ids=a["block_ids"][0]), ValueError, "block_ids must be 3-D", id="block_ids_2d"),
        pytest.param(lambda a: dict(block_ids=a["block_ids"][..., :4]), NotImplementedError, "K = 4", id="top_k_4"),
        pytest.param(lambda a: dict(block_ids=torch.zeros(HKV, TQ, 17, dtype=torch.int32, device=DEVICE)), NotImplementedError, "K = 17", id="top_k_17"),
        pytest.param(
            lambda a: dict(block_ids=torch.zeros(TQ, 4, TOP_K, dtype=torch.int32, device=DEVICE).permute(1, 0, 2)),
            NotImplementedError,
            "must be dense",
            id="block_ids_token_major",
        ),
        pytest.param(
            lambda a: dict(block_ids=torch.zeros(HKV, TOP_K, TQ, dtype=torch.int32, device=DEVICE).transpose(1, 2)),
            NotImplementedError,
            "block_ids strides",
            id="block_ids_strided_slots",
        ),
        pytest.param(lambda a: dict(cu_seqlens_q=a["cu_seqlens_q"].long()), ValueError, "cu_seqlens_q must be int32", id="cu_seqlens_q_int64"),
        pytest.param(lambda a: dict(cu_seqlens_q=a["cu_seqlens_q"].cpu()), ValueError, "cu_seqlens_q is on cpu", id="cu_seqlens_q_cpu"),
        pytest.param(lambda a: dict(cu_seqlens_q=_offsets(0)), ValueError, "cu_seqlens_q must hold", id="no_segment"),
        pytest.param(lambda a: dict(cu_seqlens_k=_offsets(0, 128, TQ)), ValueError, "cu_seqlens_k has 3", id="cu_seqlens_count"),
        pytest.param(lambda a: dict(cu_seqlens_k=_offsets(0, 0, TQ, 0)[::2]), ValueError, "cu_seqlens_k must be contiguous", id="cu_seqlens_k_strided"),
        pytest.param(lambda a: dict(fragment_indices=_offsets(0, 0)), ValueError, "fragment_indices must have B", id="fragment_count"),
        pytest.param(lambda a: dict(block_size=64), NotImplementedError, "block_size=64", id="block_size_64"),
    ],
)
def test_metadata_rejects(override, error, match):
    args = _metadata_args()
    args.update(override(args))
    with pytest.raises(error, match=match):
        _metadata(**args)


@pytest.mark.parametrize(
    "override, error, match",
    [
        pytest.param(lambda a: dict(q=a["q"].half(), k=a["k"].half(), v=a["v"].half()), NotImplementedError, "q dtype", id="fp16"),
        pytest.param(lambda a: dict(q=a["q"][..., :64], k=a["k"][..., :64], v=a["v"][..., :64]), NotImplementedError, "q head dim", id="head_dim_64"),
        pytest.param(lambda a: dict(q=a["q"].cpu()), ValueError, "q must be a CUDA tensor", id="q_cpu"),
        pytest.param(lambda a: dict(k=a["k"].cpu()), ValueError, "k is on cpu", id="k_cpu"),
        pytest.param(lambda a: dict(k=a["k"].float()), ValueError, "k must have dtype", id="k_dtype"),
        pytest.param(lambda a: dict(v=a["v"][: TQ // 2]), ValueError, "k and v must have the same shape", id="kv_shape"),
        pytest.param(lambda a: _heads(12, 1), NotImplementedError, "q heads / k/v heads = 12", id="group_12"),
        pytest.param(lambda a: _heads(16, 3), ValueError, "must be a multiple of k/v heads", id="group_not_integral"),
        pytest.param(lambda a: _heads(8, 1), NotImplementedError, "q heads / k/v heads = 8", id="group_8"),
        pytest.param(
            lambda a: dict(q=torch.zeros(TQ, 2 * HQ, 128, dtype=torch.bfloat16, device=DEVICE)[:, :HQ]), NotImplementedError, "q strides", id="q_head_slice"
        ),
        pytest.param(lambda a: dict(block_ids=a["block_ids"][..., :4]), NotImplementedError, "K = 4 slots", id="top_k_4"),
        pytest.param(
            lambda a: dict(block_ids=torch.zeros(TQ, HKV + 1, TOP_K, dtype=torch.int32, device=DEVICE)[:, :HKV].permute(1, 0, 2)),
            NotImplementedError,
            "must be dense",
            id="block_ids_token_major",
        ),
        pytest.param(lambda a: dict(q=_misaligned((TQ, HQ, 128), torch.bfloat16)), NotImplementedError, "q strides", id="q_misaligned"),
        pytest.param(lambda a: dict(block_ids=a["block_ids"][:, : TQ // 2]), ValueError, "block_ids must be", id="block_ids_tokens"),
        pytest.param(lambda a: dict(softmax_scale=torch.tensor(0.1)), TypeError, "softmax_scale", id="scale_tensor"),
        pytest.param(lambda a: dict(out=torch.empty_like(a["q"])[: TQ // 2]), ValueError, "out must have shape", id="out_shape"),
        pytest.param(lambda a: dict(out=torch.empty_like(a["q"]).half()), ValueError, "out must be torch.bfloat16", id="out_dtype"),
        pytest.param(lambda a: dict(out=_misaligned((TQ, HQ, 128), torch.bfloat16)), NotImplementedError, "out strides", id="out_misaligned"),
        pytest.param(
            lambda a: dict(out=torch.empty(TQ, 2 * HQ, 128, dtype=torch.bfloat16, device=DEVICE)[:, :HQ]), NotImplementedError, "out strides", id="out_strided"
        ),
        pytest.param(lambda a: dict(lse_out=torch.empty(TQ, HQ, device=DEVICE).bfloat16()), ValueError, "lse_out must be torch.float32", id="lse_out_dtype"),
        pytest.param(lambda a: dict(out=a["q"]), ValueError, "out must not overlap", id="out_is_q"),
        pytest.param(lambda a: dict(lse_out=_aliasing(a["q"], (TQ, HQ), torch.float32)), ValueError, "lse_out must not overlap", id="lse_out_in_q"),
        pytest.param(lambda a: dict(softmax_scale=float("nan")), ValueError, "softmax_scale must be finite", id="scale_nan"),
        pytest.param(lambda a: dict(metadata=object()), TypeError, "metadata must be a SparseAttentionMetadata", id="metadata_type"),
        pytest.param(
            lambda a: dict(metadata=_metadata(**_metadata_args(a) | dict(block_ids=a["block_ids"].clone()))),
            ValueError,
            "metadata was built from other arguments: block_ids",
            id="metadata_other_block_ids",
        ),
        pytest.param(
            lambda a: dict(metadata=_metadata(**_metadata_args(a)), block_size=256),
            ValueError,
            "metadata was built from other arguments: block_size",
            id="metadata_other_block_size",
        ),
    ],
)
def test_sparse_attention_forward_rejects(override, error, match):
    args = _attention_args()
    args.update(override(args))
    with pytest.raises(error, match=match):
        msa.sparse_attention_forward(**args)


def _indexer_args():
    return dict(
        qi=torch.zeros(TQ, 4, 128, dtype=torch.bfloat16, device=DEVICE),
        ki=torch.zeros(TQ, 1, 128, dtype=torch.bfloat16, device=DEVICE),
        cu_seqlens_q=_offsets(0, TQ),
        cu_seqlens_k=_offsets(0, TQ),
    )


@pytest.mark.parametrize(
    "override, error, match",
    [
        pytest.param(lambda a: dict(qi=a["qi"].float(), ki=a["ki"].float()), NotImplementedError, "qi dtype", id="fp32"),
        pytest.param(lambda a: dict(qi=a["qi"][:, :3]), NotImplementedError, "qi with 3 index heads", id="index_heads_3"),
        pytest.param(lambda a: dict(ki=a["ki"].expand(TQ, 2, 128).contiguous()), NotImplementedError, "ki with 2 heads", id="ki_heads"),
        pytest.param(lambda a: dict(ki=a["ki"].half()), ValueError, "ki must have dtype", id="ki_dtype"),
        pytest.param(lambda a: dict(top_k=8), NotImplementedError, "top_k=8", id="top_k_8"),
        pytest.param(lambda a: dict(block_size=256), NotImplementedError, "block_size=256", id="block_size_256"),
        pytest.param(lambda a: dict(cu_seqlens_k=_offsets(0, 128, TQ)), ValueError, "cu_seqlens_k has 3", id="cu_seqlens_count"),
        pytest.param(
            lambda a: dict(qi=torch.zeros(TQ, 8, 128, dtype=torch.bfloat16, device=DEVICE)[:, :4]), NotImplementedError, "qi strides", id="qi_head_slice"
        ),
        pytest.param(lambda a: dict(softmax_scale=-0.1), ValueError, "softmax_scale must be positive", id="scale_negative"),
        pytest.param(
            lambda a: dict(block_ids_out=torch.empty(1, 1, 16, dtype=torch.int32, device=DEVICE)),
            ValueError,
            "block_ids_out must have shape",
            id="ids_out_shape",
        ),
        pytest.param(lambda a: dict(lse_out=torch.empty(1, device=DEVICE)), ValueError, "lse_out must have shape", id="lse_out_shape"),
        pytest.param(
            lambda a: dict(block_ids_out=_aliasing(a["qi"], (4, TQ, 16), torch.int32)),
            ValueError,
            "block_ids_out must not overlap",
            id="ids_out_in_qi",
        ),
    ],
)
def test_indexer_forward_rejects(override, error, match):
    args = _indexer_args()
    args.update(override(args))
    with pytest.raises(error, match=match):
        msa.indexer_forward(**args)


def _shared_scores_and_ids():
    """``block_scores`` and ``block_ids_out`` in one allocation."""
    block_ids_out = torch.empty(4, TQ, 16, dtype=torch.int32, device=DEVICE)
    return dict(block_scores=_aliasing(block_ids_out, (4, TQ, 2), torch.float32), block_ids_out=block_ids_out)


def _top_k_args():
    return dict(
        block_scores=torch.zeros(4, TQ, TQ // 128, dtype=torch.float32, device=DEVICE),
        cu_seqlens_q=_offsets(0, TQ),
        cu_seqlens_k=_offsets(0, TQ),
        max_seqlen_k=TQ,
    )


@pytest.mark.parametrize(
    "override, error, match",
    [
        pytest.param(lambda a: dict(block_scores=a["block_scores"].bfloat16()), NotImplementedError, "block_scores dtype", id="bf16"),
        pytest.param(lambda a: dict(block_scores=a["block_scores"][0]), ValueError, "block_scores must be", id="scores_2d"),
        pytest.param(lambda a: dict(max_seqlen_k=TQ + 1), ValueError, "block_scores must have N >= ceil", id="too_few_blocks"),
        pytest.param(lambda a: dict(max_seqlen_k=1.5), TypeError, "max_seqlen_k must be a Python int", id="max_seqlen_float"),
        pytest.param(lambda a: dict(max_seqlen_k=torch.tensor(TQ)), TypeError, "max_seqlen_k must be a Python int", id="max_seqlen_tensor"),
        pytest.param(lambda a: dict(max_seqlen_k=-1), ValueError, "max_seqlen_k must be >= 0", id="max_seqlen_negative"),
        pytest.param(
            lambda a: dict(block_scores=a["block_scores"].transpose(0, 2).contiguous().transpose(0, 2)),
            NotImplementedError,
            "block_scores strides",
            id="strided_blocks",
        ),
        pytest.param(lambda a: dict(top_k=32), NotImplementedError, "top_k=32", id="top_k_32"),
        pytest.param(
            lambda a: dict(block_ids_out=torch.empty(a["block_scores"].shape[:2] + (16,), dtype=torch.int64, device=DEVICE)),
            ValueError,
            "block_ids_out must be torch.int32",
            id="ids_out_dtype",
        ),
        pytest.param(lambda a: dict(fragment_indices=_offsets(0).long()), ValueError, "fragment_indices must be int32", id="fragment_int64"),
        pytest.param(lambda a: _shared_scores_and_ids(), ValueError, "block_ids_out must not overlap", id="ids_out_in_scores"),
    ],
)
def test_top_k_forward_rejects(override, error, match):
    args = _top_k_args()
    args.update(override(args))
    with pytest.raises(error, match=match):
        msa.top_k_forward(**args)


@pytest.mark.parametrize("entry", ["sparse_attention_forward", "indexer_forward", "top_k_forward"])
def test_old_dsl_fails_before_kernel_import(monkeypatch, entry):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("MSA kernels target compute capability 10.0 and 10.3")
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.7.0")))
    args = {"sparse_attention_forward": _attention_args, "indexer_forward": _indexer_args, "top_k_forward": _top_k_args}[entry]()
    with pytest.raises(ImportError, match="found 4.7.0"):
        getattr(msa, entry)(**args)
