# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan-time compile and execute-time binding of the vendored CuTe DSL MLA decode kernels.

Contract (``contract.mismatch`` holds the plan-time half): dense Q ``[B, H, S_q, 576]`` stored token-major, a paged latent
pool ``[pages, 1, page, 576]`` whose first 512 elements are V (the graph's V is that view, read through the same block
table), per-request ``seq_len_kv``, compact O ``[B, H, S_q, 512]`` stored ``[B, S_q, H, 512]``. The split count is fixed
per plan; the caller's workspace holds the per-row LSE the kernel always writes and, when split, the fp32 partials.
"""

import json
import math
from types import SimpleNamespace

from . import contract

_LSE_ALIGN = 256


def _strides(t):
    return tuple(int(x) for x in t.get_stride())


def _dims(t):
    return tuple(int(x) for x in t.get_dim())


def _round(n: int, a: int) -> int:
    return -(-n // a) * a


class MlaDecodeExecutor:
    """One graph's compiled MLA decode launch."""

    def __init__(self, facts, knobs, fp8: bool):
        import cutlass
        import cutlass.cute as cute
        from cutlass import Float32, Int32

        from cudnn.frost.compiled_cache import compile_cached

        from .mla_decode_fp16 import BlackwellMultiHeadLatentAttentionForwardFP16
        from .mla_decode_fp8 import BlackwellMultiHeadLatentAttentionForwardFP8

        _attribute_kernels()

        self._facts = facts
        b, h, s_q, sms = facts.b, facts.h_q, facts.s_q, int(facts.device_sm_count)
        split = knobs.split_kv if knobs is not None and knobs.split_kv else contract.choose_split(b, h, s_q, facts.s_kv, sms)
        self.split_kv = split
        self.knobs = SimpleNamespace(tile_m=contract.TILE_M, tile_n=contract.TILE_N, cga=contract.CGA, pack_gqa=True, split_kv=split)
        q_tiles = contract.q_tiles(h, s_q)
        kernel_cls = BlackwellMultiHeadLatentAttentionForwardFP8 if fp8 else BlackwellMultiHeadLatentAttentionForwardFP16
        self._lse_bytes = _round(b * s_q * h * 4, _LSE_ALIGN)
        self._partial_bytes = kernel_cls.get_workspace_size(contract.TILE_M, q_tiles, contract.LATENT, b, split, cutlass.Float32)
        self.workspace_bytes = self._lse_bytes + self._partial_bytes
        self._scale = float(facts.scale) if facts.scale is not None else 1.0 / math.sqrt(facts.d_qk)

        in_dtype = _CUTLASS_DTYPES[str(facts.dtype)]
        out_dtype = _CUTLASS_DTYPES[str(facts.dtype_o)]
        major, minor = facts.device_cc
        arch = f"sm_{major}{minor}a"
        reducer_d_tiles = 2 if split > 1 and b * s_q * h * 4 <= sms else 1
        reducer_max_splits = min(contract.MAX_SPLITS, max(4, 1 << (split - 1).bit_length()))
        config = dict(
            fp8=fp8,
            out=str(facts.dtype_o),
            heads=h,
            s_q=s_q,
            page=facts.page_size,
            split=split > 1,
            d_tiles=reducer_d_tiles,
            max_splits=reducer_max_splits,
            arch=arch,
            clusters=sms // 2,
        )
        kernel = kernel_cls(
            acc_dtype=cutlass.Float32,
            lse_dtype=cutlass.Float32,
            mma_qk_tiler_mn=(contract.TILE_M, contract.TILE_N),
            mma_pv_tiler_mn=(contract.TILE_M, 256),
            max_active_clusters=sms // 2,
            page_size=facts.page_size,
            skip_correction_threshold=0.0,
            is_persistent=False,
            is_var_seq=True,
            is_var_split_kv=False,
            enable_pdl=False,
            is_var_q=False,
            num_heads=h,
            seq_len_q=s_q,
            reducer_d_tiles=reducer_d_tiles,
            reducer_max_splits=reducer_max_splits,
            arch=arch,
        )
        # One symbol per logical extent, shared by every tensor that has it (latent and rope divisible by 16): without the
        # shared, aligned latent extent of O the unsplit epilogue's stores do not vectorize (~1.28x on the kernel).
        sym = cute.sym_int
        batch, seq_q, heads, latent, rope = sym(), sym(), sym(), sym(divisibility=16), sym(divisibility=16)
        pages, page, table_width = sym(), sym(), sym()
        q4 = lambda d: cute.runtime.make_fake_tensor(in_dtype, (batch, seq_q, heads, d), stride=(sym(), sym(), sym(), 1), assumed_align=16)
        kv3 = lambda d: cute.runtime.make_fake_tensor(in_dtype, (pages, page, d), stride=(sym(), sym(), 1), assumed_align=16)
        compact = cute.runtime.make_fake_compact_tensor
        scalar = lambda: compact(cutlass.Float32, (1,), assumed_align=4)
        has_amax = fp8 and facts.amax_o_t is not None and not facts.amax_o_t.get_is_virtual()
        config["amax"] = has_amax
        self._compiled = compile_cached(
            kernel,
            q4(latent),
            q4(rope),
            kv3(latent),
            kv3(rope),
            compact(cutlass.Int32, (batch, table_width), stride_order=(1, 0), assumed_align=4),
            compact(out_dtype, (batch, seq_q, heads, latent), stride_order=(3, 2, 1, 0), assumed_align=16),
            compact(cutlass.Float32, (batch, seq_q, heads), stride_order=(2, 1, 0), assumed_align=16),
            compact(cutlass.Int8, (sym(64),), assumed_align=32) if split > 1 else None,
            Int32(1),
            compact(cutlass.Int32, (batch,), assumed_align=4),
            None,
            None,
            Int32(0),
            None,
            Float32(1.0),
            Float32(1.0),
            Float32(1.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            *(scalar() for _ in range(4 if fp8 else 0)),
            *((scalar(),) if fp8 and has_amax else ()),
            options=f"--enable-tvm-ffi --opt-level 2 --gpu-arch {arch}",
            cache_key="sdpa_fwd_sm100_mla_decode|" + json.dumps(config, sort_keys=True),
            symbol=contract.FP8_NAME if fp8 else contract.NAME,
        )
        self._args = (Int32, Float32)
        tensors = [facts.q_t, facts.k_t, facts.v_t, facts.o_t, facts.seq_kv_t, facts.paged_k_table_t, facts.paged_v_table_t]
        self._ports = tensors
        self._scale_ports = [facts.descale_q_t, facts.descale_k_t, facts.descale_v_t, facts.scale_o_t] if fp8 else []
        self._amax_port = facts.amax_o_t if fp8 and facts.amax_o_t is not None and not facts.amax_o_t.get_is_virtual() else None
        tensors = tensors + self._scale_ports + ([self._amax_port] if self._amax_port is not None else [])
        self.binding = SimpleNamespace(bound_tensors=lambda: list(tensors))

    def execute_resolved(self, resolved, workspace=None, stream=None):
        import torch
        from cuda.bindings import driver as cuda

        f = self._facts
        q, k, v, o, seq_kv, k_table, v_table = (_as_tensor(resolved[id(t)]) for t in self._ports)
        if v.data_ptr() != k.data_ptr() or v_table.data_ptr() != k_table.data_ptr():
            raise ValueError(f"{contract.NAME}: V must be the latent prefix of K (same storage) read through the K block table")
        b, h, s_q = f.b, f.h_q, f.s_q
        qs, ks = _strides(f.q_t), _strides(f.k_t)
        pages, page = _dims(f.k_t)[0], f.page_size
        q_view = torch.as_strided(q, (b, s_q, h, contract.LATENT + contract.ROPE), (qs[0], qs[2], qs[1], 1), q.storage_offset())
        kv_view = torch.as_strided(k, (pages, page, contract.LATENT + contract.ROPE), (ks[0], ks[2], 1), k.storage_offset())
        table = torch.as_strided(k_table, (b, _dims(f.paged_k_table_t)[2]), (_strides(f.paged_k_table_t)[0], 1), k_table.storage_offset())
        seqs = torch.as_strided(seq_kv, (b,), (_strides(f.seq_kv_t)[0],), seq_kv.storage_offset())
        out = torch.as_strided(o, (b, s_q, h, contract.LATENT), (s_q * h * contract.LATENT, h * contract.LATENT, contract.LATENT, 1), o.storage_offset())
        ws = workspace.view(torch.uint8) if workspace is not None else None
        lse = ws[: b * s_q * h * 4].view(torch.float32).view(b, s_q, h)
        partials = ws[self._lse_bytes : self._lse_bytes + self._partial_bytes].view(torch.int8) if self._partial_bytes else None
        Int32, Float32 = self._args
        L = contract.LATENT
        extra = [_as_tensor(resolved[id(t)]).view(-1)[:1].view(torch.float32) for t in self._scale_ports]
        if self._amax_port is not None:
            amax = _as_tensor(resolved[id(self._amax_port)]).view(-1)[:1]
            if not self._partial_bytes:
                amax.zero_()  # unsplit: the attention epilogue max-merges into it; split: the kernel clears it itself
            extra.append(amax)
        self._compiled(
            q_view[..., :L],
            q_view[..., L:],
            kv_view[:, :, :L],
            kv_view[:, :, L:],
            table,
            out,
            lse,
            partials,
            Int32(self.split_kv),
            seqs,
            None,
            None,
            Int32(0),
            None,
            Float32(self._scale),
            Float32(1.0),
            Float32(1.0),
            cuda.CUstream(int(stream)),
            *extra,
        )


_ATTRIBUTED = False


def _attribute_kernels():
    """Rule 6's cuDNN symbol prefix for the vendored kernels, applied here so their files stay byte-identical upstream."""
    global _ATTRIBUTED
    if _ATTRIBUTED:
        return
    from .mla_decode_fp16 import BlackwellMultiHeadLatentAttentionForwardFP16
    from .mla_decode_fp8 import BlackwellMultiHeadLatentAttentionForwardFP8
    from .mla_reducer import MLAReducer

    for kernel in (
        BlackwellMultiHeadLatentAttentionForwardFP16.split_kv_kernel,
        BlackwellMultiHeadLatentAttentionForwardFP8.split_kv_kernel,
        MLAReducer.reduction_kernel,
    ):
        kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)
    _ATTRIBUTED = True


def _as_tensor(buf):
    if not hasattr(buf, "data_ptr"):
        raise ValueError(f"{contract.NAME}: variant-pack buffers must be tensors (got {type(buf).__name__})")
    return buf


def _cutlass_dtypes():
    import cutlass

    import cudnn

    return {
        str(cudnn.data_type.BFLOAT16): cutlass.BFloat16,
        str(cudnn.data_type.HALF): cutlass.Float16,
        str(cudnn.data_type.FP8_E4M3): cutlass.Float8E4M3FN,
    }


class _LazyDtypes(dict):
    def __missing__(self, key):
        self.update(_cutlass_dtypes())
        if key not in self:
            raise NotImplementedError(f"{contract.NAME}: dtype {key} is not served")
        return dict.__getitem__(self, key)


_CUTLASS_DTYPES = _LazyDtypes()


def lower(spec, facts, knobs, *, fp8: bool = False):
    return MlaDecodeExecutor(facts, knobs, fp8)
