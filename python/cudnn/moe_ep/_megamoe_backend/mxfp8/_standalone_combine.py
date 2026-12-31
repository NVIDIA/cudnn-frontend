# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rubin dgrad row-pool consumer. Loaded only during SM preparation."""

from dataclasses import dataclass
from threading import RLock
from typing import Any, NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cutlass_dsl import Int32, Int64

from ..cutedsl_src.communication.nvlink_domain.combine_push.kernel import CombinePush
from ..cutedsl_src.communication.nvlink_domain.symmetric_buffer import SymmetricBufferHost
from ..cutedsl_src.helpers.topk_reduce import TopkReduce
from ..cutedsl_src.quant_def import CombineFormat
from ._combine_common import bind_combine_views, producer_offsets

_CACHE = {}
_LOCK = RLock()


class PushResources(NamedTuple):
    row_bytes: int
    counter_words: int
    aux_words: int


@dataclass(frozen=True)
class PreparedStandalone:
    producer: Any
    resources: PushResources
    rows_offset: int
    metadata_offset: int
    counts_offset: int
    push: Any
    reduce: Any

    @property
    def landing_bytes(self):
        c = self.producer.config
        return c.max_tokens_per_rank * c.top_k * self.resources.row_bytes

    def abi(self):
        return dict(mode="standalone", resources=self.resources._asdict(), offsets=[self.rows_offset, self.metadata_offset, self.counts_offset])

    def bind(self, flat, backward):
        v = bind_combine_views(self, flat, backward)
        mapper = flat.peer_mapping
        c = self.producer.config
        if mapper.world_size != c.world_size or len(mapper.offsets) != c.world_size:
            raise ValueError("standalone combine peer mapping does not match EP group")
        # Epoch state survives subsequent launches, including graph replay.
        v["counter"].zero_()
        v["aux"].zero_()
        args = (v["rows"], v["metadata"], v["counts"], v["landing"], v["counter"], v["aux"], mapper.base_address, tuple(mapper.offsets), mapper.rank)
        data, scales, _ = CombinePush.row_layout(c.hidden, c.combine_format)
        landing = v["landing"]
        planes = (landing[..., :data].view(torch.float8_e4m3fn if scales else torch.bfloat16),)
        if scales:
            planes += (landing[..., data : data + scales].view(torch.float8_e8m0fnu),)
        return args, planes

    def launch(self, buffers, dx, tokens, stream):
        args, planes = buffers
        handle = cuda.CUstream(stream.cuda_stream)
        # Even an empty source rank can own experts processing peer tokens.
        self.push(*args, handle)
        if tokens:
            self.reduce(planes, dx, tokens, handle)


class _Launch:
    def __init__(self, config):
        c = config
        self.world = c.world_size
        self.hidden = c.hidden
        self.fmt = CombineFormat.parse(c.combine_format)
        self.push = CombinePush(c.hidden, c.top_k, self.world, experts=c.num_experts, pad=c.token_padding_block, combine_format=c.combine_format)
        self.reduce = TopkReduce(c.hidden, c.top_k, self.fmt)

    @cute.jit
    def push_rows(
        self,
        rows: cute.Tensor,
        metadata: cute.Tensor,
        counts: cute.Tensor,
        landing: cute.Tensor,
        counter: cute.Tensor,
        aux: cute.Tensor,
        base: Int64,
        offsets: tuple,
        rank: Int32,
        stream: cuda.CUstream,
    ):
        mapper = SymmetricBufferHost(base, offsets, rank, self.world)
        self.push(rows, metadata, counts, landing, counter, aux, mapper, rank, stream)

    @cute.jit
    def reduce_rows(self, planes: tuple, dx: cute.Tensor, tokens: Int32, stream: cuda.CUstream):
        active = cute.make_tensor(dx.iterator, cute.make_layout((tokens, self.hidden), stride=(self.hidden, 1)))
        if cutlass.const_expr(self.fmt.is_quantized):
            self.reduce(planes[0], planes[1], active, None, stream)
        else:
            self.reduce(planes[0], None, active, None, stream)

    def compile(self, c, pool):
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor

        def tensor(dtype, shape, align=16):
            return make_fake_compact_tensor(dtype, shape, stride_order=tuple(reversed(range(len(shape)))), assumed_align=align)

        t, k = c.max_tokens_per_rank, c.top_k
        _, scales, width = self.push.row_layout(c.hidden, self.fmt)
        stream = make_fake_stream(use_tvm_ffi_env_stream=False)
        compile_ffi = cute.compile[cute.EnableTVMFFI(True)]
        push = compile_ffi(
            self.push_rows,
            tensor(cutlass.Uint8, (pool, width)),
            tensor(Int64, (pool,), 8),
            tensor(Int32, (c.num_experts,), 4),
            tensor(cutlass.Uint8, (t, k, width)),
            tensor(Int64, (self.push.counter_words,), 8),
            tensor(Int32, (self.push.aux_words,), 4),
            Int64(0),
            tuple(Int64(0) for _ in range(self.world)),
            Int32(0),
            stream,
        )
        pitch = width if scales else width // 2
        planes = (make_fake_tensor(self.fmt.act_dtype, (t, k, c.hidden), (k * pitch, pitch, 1), assumed_align=16),)
        if scales:
            planes += (make_fake_tensor(self.fmt.scale_dtype, (t, k, scales), (k * width, width, 1), assumed_align=16),)
        reduce = compile_ffi(self.reduce_rows, planes, tensor(cutlass.BFloat16, (t, c.hidden)), Int32(0), stream)
        return push, reduce


def prepare_standalone(producer):
    c = producer.config
    entry = _Launch(c)
    push = entry.push
    width = push.row_layout(c.hidden, entry.fmt)[2]
    resources = PushResources(width, push.counter_words, push.aux_words)
    offsets = producer_offsets(producer, width)
    pool = producer.pool_token_capacity
    terminal = push.push_ctas * push.role.warps * push.role.plan.chains_per_warp * push.role.plan.CHUNK_ROWS
    if pool + terminal >= 1 << 31 or c.max_tokens_per_rank * c.hidden >= 1 << 31:
        raise ValueError("standalone combine exceeds the Int32 work counter range")
    key = (producer.device, producer.architecture, c, pool)
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = entry.compile(c, pool)
        return PreparedStandalone(producer, resources, *offsets, *_CACHE[key])
