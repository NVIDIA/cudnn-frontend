# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Routed MXFP4 expert FFNs with BF16 activations. Both GEMMs decode the weights in the mainloop."""

from dataclasses import dataclass

import torch

from cudnn.quantize.batch_invariant.api import MAX_ROW_BYTES, mxfp4_quantize_forward

from . import spec
from .spec_w4a16 import K_ALIGN, MX_BLOCK, w4a16_knobs


def _scale_words(scales):
    # Four UE8M0 bytes per K tile, contiguous across weight rows. Even a single
    # tile needs a fresh copy: the checkpoint bytes can start at an odd offset.
    e, n, blocks = scales.shape
    return scales.reshape(e, n, blocks // 4, 4).permute(0, 2, 1, 3).clone(memory_format=torch.contiguous_format).view(torch.int32).view(e, blocks // 4, n)


def _pack(weight, scale, interleave, device):
    from ._bf16 import interleave_fc1

    if scale is not None:
        codes, scale = weight.to(device), scale.to(device)
        if interleave:
            codes, scale = interleave_fc1(codes), interleave_fc1(scale)
        return codes.contiguous(), _scale_words(scale)

    # Bound preparation workspace to one expert, including for CPU-resident weights.
    e, n, k = weight.shape
    codes = torch.empty((e, n, k // 2), dtype=torch.uint8, device=device)
    words = torch.empty((e, k // K_ALIGN, n), dtype=torch.int32, device=device)
    for i in range(e):
        rows = weight[i].to(device=device, dtype=torch.bfloat16).resolve_neg().contiguous()
        if interleave:
            rows = interleave_fc1(rows.unsqueeze(0))[0]
        c, s = mxfp4_quantize_forward(rows, sf_layout="linear")
        codes[i].copy_(c)
        words[i].copy_(_scale_words(s.unsqueeze(0))[0])
    return codes, words


def _check_activation(gated, act, params):
    if act not in (spec.ACTS if gated else spec.UNGATED_ACTS):
        raise ValueError(f"invalid mxfp4_bf16 activation {act!r} for gated={gated}")
    names = spec.ACT_PARAMS.get(act, ())
    required = 1 if act in ("situ", "powlu") else len(names)
    if len(params) != len(names) or any(v is None for v in params[:required]):
        raise ValueError(f"activation {act!r} takes activation_params {names}")


@dataclass(frozen=True)
class MoEWeightsW4A16:
    """Prepared MXFP4 experts for BF16 activations.

    ``w1i`` and ``w2`` contain packed E2M1 codes. Gated FC1 rows are interleaved in
    groups of eight up and eight gate rows. Each ``s1t`` or ``s2t`` int32 word holds
    four UE8M0 bytes, with shape [experts, K / 128, output rows].
    """

    w1i: torch.Tensor
    s1t: torch.Tensor
    w2: torch.Tensor
    s2t: torch.Tensor
    gated: bool
    act: str
    params: tuple

    @property
    def num_experts(self):
        return self.w1i.shape[0]

    @property
    def hidden_size(self):
        return self.w1i.shape[2] * 2

    @property
    def intermediate_size(self):
        return self.w1i.shape[1] // 2 if self.gated else self.w1i.shape[1]

    def __post_init__(self):
        object.__setattr__(self, "params", spec.params_key(self.params))
        _check_activation(self.gated, self.act, self.params)
        self.validate()

    def validate(self):
        for name, codes, words in (("fc1", self.w1i, self.s1t), ("fc2", self.w2, self.s2t)):
            if not isinstance(codes, torch.Tensor) or codes.dtype != torch.uint8 or codes.ndim != 3:
                raise TypeError(f"{name} must contain rank-three uint8 packed codes")
            e, n, kb = codes.shape
            if not isinstance(words, torch.Tensor) or words.dtype != torch.int32 or words.shape != (e, 2 * kb // K_ALIGN, n):
                raise ValueError(f"{name} needs int32 block_scales in K-tile-major layout")
            for t in (codes, words):
                if t.device != self.w1i.device or not t.is_contiguous() or t.data_ptr() % 16 or t.is_neg():
                    raise ValueError(f"{name} codes and block_scales must be contiguous, 16-byte aligned and on the same device without negative views")
        _check_shape(self.w1i, self.w2, self.gated, packed=True)

    @classmethod
    def prepare(cls, fc1, fc2, *, block_scales, device, gated, act, params):
        act = act if act is not None else ("silu" if gated else "relu2")
        _check_activation(gated, act, params)
        if block_scales is None:
            if not fc1.is_floating_point() or not fc2.is_floating_point():
                raise TypeError("mxfp4_bf16 takes floating weights converted to bf16 or uint8 codes with block_scales")
            s1 = s2 = None
        else:
            if not isinstance(block_scales, (tuple, list)) or len(block_scales) != 2:
                raise ValueError("block_scales must be a pair of FC1 and FC2 scale tensors")
            s1, s2 = block_scales
            for w, s in ((fc1, s1), (fc2, s2)):
                if not isinstance(s, torch.Tensor) or s.dtype != torch.uint8 or w.dtype != torch.uint8:
                    raise TypeError("packed weights and block_scales must have dtype uint8")
                if s.shape != (*w.shape[:2], w.shape[2] * 2 // MX_BLOCK) or s.device != w.device or s.is_neg() or w.is_neg():
                    raise ValueError("block_scales must contain one UE8M0 byte per 32 weights on the weights' device without negative views")
        _check_shape(fc1, fc2, gated, packed=block_scales is not None)
        w1i, s1t = _pack(fc1, s1, gated, device)
        w2, s2t = _pack(fc2, s2, False, device)
        return cls(w1i, s1t, w2, s2t, gated, act, params)

    def view(self) -> dict:
        """The prepared tensors and activation metadata stored in a FlashInfer MoEWeightPack."""
        return dict(w1i=self.w1i, s1t=self.s1t, w2=self.w2, s2t=self.s2t, gated=self.gated, act=self.act, params=self.params)

    @classmethod
    def from_view(cls, view: dict) -> "MoEWeightsW4A16":
        """Restore a prepared view without quantizing or interleaving it again."""
        gated = bool(view.get("gated", True))
        return cls(view["w1i"], view["s1t"], view["w2"], view["s2t"], gated, view.get("act", "silu" if gated else "relu2"), tuple(view.get("params", ())))


def _check_shape(fc1, fc2, gated, packed):
    e, n, width = fc1.shape
    h, i = width * (2 if packed else 1), n // 2 if gated else n
    if h <= 0 or i <= 0 or h % K_ALIGN or i % K_ALIGN:
        raise ValueError(f"mxfp4_bf16 requires H and I to be positive multiples of {K_ALIGN}")
    if not 1 <= e <= spec.MAX_E or (gated and n % 2) or fc2.shape != (e, h, i // 2 if packed else i):
        raise ValueError(f"incompatible mxfp4_bf16 fc1 and fc2 shapes for gated={gated}, expected 1 to {spec.MAX_E} experts")
    # Check both BF16 row widths before allocating or quantizing the first matrix.
    if not packed and max(h, i) * 2 > MAX_ROW_BYTES:
        raise ValueError(f"mxfp4_bf16 requires H and I to be at most {MAX_ROW_BYTES // 2} for floating weights")


def _launch(rows, codes, words, out, counts, cfg, chain):
    from . import _bf16
    from .blocks.swap_w4a16 import K256_MAX_TOKEN_TILE, get_compiled_swapped_w4a16

    e, n, _ = codes.shape
    k256 = rows.shape[1] % (2 * K_ALIGN) == 0 and cfg.tile_n <= K256_MAX_TOKEN_TILE
    kernel = get_compiled_swapped_w4a16(cfg, chain, k256)
    grid = _bf16.launch_grid(rows.device, cfg, out.shape[0], e, n)
    # Contiguous views may have arbitrary singleton strides. Restore the aligned
    # pitches promised to TMA for a single expert or a single K tile.
    codes = codes.view(*codes.shape).permute(1, 2, 0)
    words = words.view(*words.shape).permute(2, 1, 0)
    kernel(rows.unsqueeze(-1), codes, words, out, counts, grid)


def fused_moe_w4a16(x, ids, scales, w, out, *, plan, finalize, w_round, num_experts):
    """Use the BF16 permutation and slot-order fold with packed weights in both grouped GEMMs."""
    from . import _bf16
    from .blocks.epilogue import GroupedChain
    from .blocks.swap_w4a16 import default_token_tile

    rows = ids.numel()
    k = ids.shape[1]
    counts, dest, src = plan if plan is not None else _bf16.permute_plan(ids, w.num_experts)
    cfg = w4a16_knobs(default_token_tile(-(-rows // num_experts)))
    # The last expert's final token tile may read past the logical rows.
    x_buf, _ = _bf16.gather_rows(x, src, k, rows, cfg.tile_n, "bf16")
    a = x.new_empty((rows + cfg.tile_n, w.intermediate_size))
    chain = GroupedChain("glu" if w.gated else "act", w.act, "bf16", w.params)
    _launch(x_buf, w.w1i, w.s1t, a[:rows], counts, cfg, chain)
    # A shard may leave slots unwritten. Only deferred combine exposes these rows.
    y = (torch.empty if finalize else torch.zeros)((rows, w.hidden_size), dtype=x.dtype, device=x.device)
    _launch(a, w.w2, w.s2t, y, counts, cfg, GroupedChain())
    if finalize:
        _bf16.combine_rows(y, dest, scales, out, k, w_round)
        return out
    return out, dict(y=y, dest=dest)
