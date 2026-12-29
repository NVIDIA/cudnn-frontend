# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Compile per device, head geometry, dtype and scale kinds. Row and list extents stay dynamic."""

import threading

import torch

from cudnn._api import kernel_range

LATENT_DIM = 512
_plans = {}
_lock = threading.Lock()


def _fake_scale(is_tensor: bool):
    import cutlass
    import cutlass.cute as cute

    if is_tensor:
        return cute.runtime.make_fake_compact_tensor(cutlass.Float32, (1,), stride_order=(0,), assumed_align=4)
    return cutlass.Float32(1.0)


def _build_kernel(device, num_qo_heads, dtype, rope_dim):
    """Keep both CTAs on one row and fold its complete key list in order."""
    from .kernel.mla_decode.throughput_2cta.kernel import MlaDecodeTs

    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    kernel = MlaDecodeTs(
        page_size=1,
        max_active_clusters=sm_count // 2,
        is_persistent=True,
        is_var_seq=False,
        is_var_split_kv=False,
        static_split_kv=1,
        qkv_dtype=dtype,
        out_dtype="bf16",
        rope_dim=rope_dim,
        num_heads=num_qo_heads,
        seq_len_q=1,
        batch_size=1,
        mask_type="dense",
        softmax_rescale_threshold_log2=0.0,
        fixed_seqlen=True,
    )
    kernel.kv_cache_format = "native"
    kernel.extra_kv_cache_format = "native"
    kernel.sparse_gather_warps = 8 if dtype == "bf16" else 1
    kernel.sparse_kv_stages = 7 if dtype == "bf16" else 0
    kernel.sparse_uniform_pages = False
    kernel.sparse_balanced_registers = False
    kernel.lse_base_on_e = False
    kernel.runtime_kv_lengths = False
    kernel.use_kv_bounds = False
    kernel.zero_empty_rows = False
    kernel.output_quant = None
    kernel.assume_valid_prefix = False
    kernel.fuse_sparse_epilogue = True
    kernel.fuse_sparse_reduction = False
    kernel.direct_sparse = True
    kernel.direct_sparse_capacities = (1, 0)
    return kernel


def _compile(device, num_qo_heads, q_dtype, rope_dim, scale_is_tensor):
    kernel = _build_kernel(device, num_qo_heads, "bf16" if q_dtype == torch.bfloat16 else "e4m3", rope_dim)
    import cutlass
    import cutlass.cute as cute

    from .kernel.mla_decode.helpers.diagnostics import mla_build_diagnostics

    latent = LATENT_DIM
    query_dim = latent + rope_dim
    rope_view = rope_dim or latent
    qkv = {torch.bfloat16: cutlass.BFloat16, torch.float8_e4m3fn: cutlass.Float8E4M3FN}[q_dtype]
    pages = cute.sym_int()
    batch = cute.sym_int()
    q_stride = (query_dim, 1, num_qo_heads * query_dim, num_qo_heads * query_dim)
    q_latent = cute.runtime.make_fake_tensor(qkv, (num_qo_heads, latent, 1, batch), stride=q_stride, assumed_align=16)
    q_rope = cute.runtime.make_fake_tensor(qkv, (num_qo_heads, rope_view, 1, batch), stride=q_stride, assumed_align=16)
    c_latent = cute.runtime.make_fake_tensor(qkv, (1, latent, pages), stride=(query_dim, 1, query_dim), assumed_align=16)
    c_extra = cute.runtime.make_fake_tensor(
        qkv,
        (1, query_dim, cute.sym_int()),
        stride=(query_dim, 1, query_dim),
        assumed_align=16,
    )
    page_offsets = cute.runtime.make_fake_tensor(
        cutlass.Int32,
        (cute.sym_int(), batch),
        stride=(1, cute.sym_int64(divisibility=1)),
        assumed_align=4,
    )
    out_row = num_qo_heads * latent
    out = cute.runtime.make_fake_tensor(
        cutlass.BFloat16,
        (num_qo_heads, latent, 1, batch),
        stride=(latent, 1, out_row, out_row),
        assumed_align=16,
    )
    lse = cute.runtime.make_fake_tensor(
        cutlass.Float32,
        (num_qo_heads, 1, batch),
        stride=(1, num_qo_heads, num_qo_heads),
        assumed_align=4,
    )
    lengths = cute.runtime.make_fake_compact_tensor(cutlass.Int32, (batch,), stride_order=(0,), assumed_align=4)

    def indices():
        return cute.runtime.make_fake_tensor(
            cutlass.Int32,
            (batch, cute.sym_int()),
            stride=(cute.sym_int64(), 1),
            assumed_align=4,
        )

    sparse_inputs = (indices(), indices(), lengths, lengths, _fake_scale(False), _fake_scale(False))
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    with mla_build_diagnostics():
        return cute.compile[cute.FrontendNext](
            kernel,
            q_latent,
            q_rope,
            c_latent,
            c_extra,
            page_offsets,
            out,
            lse,
            None,
            cutlass.Int32(1),
            lengths,
            None,
            sparse_inputs,
            _fake_scale(scale_is_tensor[0]),
            _fake_scale(scale_is_tensor[1]),
            stream,
            None,
            cutlass.Int32(0),
            None,
            options="--enable-tvm-ffi --opt-level 2",
        )


def launch(query, kv_cache, indices, lengths, output, lse, softmax_scale, output_scale):
    rows, heads, dim = query.shape
    if not rows:
        return
    kinds = (isinstance(softmax_scale, torch.Tensor), isinstance(output_scale, torch.Tensor))
    key = (query.device, heads, query.dtype, dim - LATENT_DIM, kinds)
    compiled = _plans.get(key)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up sparse_mla_forward with the same device, heads, dtype, width and scale kinds before capture")
        with _lock:
            compiled = _plans.get(key)
            if compiled is None:
                compiled = _plans[key] = _compile(*key)

    # The second KV source is disabled at compile time. Bind read-only
    # aliases to its ABI slots, so no per-batch scratch or initialization is needed.
    q = query.view(rows, 1, heads, dim).permute(2, 3, 1, 0)
    c = kv_cache.view(-1, 1, dim).permute(1, 2, 0)
    with kernel_range("sparse_mla_fwd"):
        compiled(
            q[:, :LATENT_DIM],
            q[:, LATENT_DIM:] if dim > LATENT_DIM else q,
            c[:, :LATENT_DIM],
            c,
            indices.transpose(0, 1),
            output.view(rows, 1, heads, LATENT_DIM).permute(2, 3, 1, 0),
            lse.view(rows, 1, heads).permute(2, 1, 0),
            None,
            1,
            lengths,
            None,
            (indices, indices, lengths, lengths, -float("inf"), 1.0),
            softmax_scale,
            output_scale,
            None,
            1,
            None,
        )
