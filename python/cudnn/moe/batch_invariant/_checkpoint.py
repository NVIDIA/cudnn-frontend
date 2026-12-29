# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Lossless checkpoint packing for the existing batch-invariant FP8 and FP4 expert classes.

Adapted from FlashInfer's flashinfer/fused_moe/batch_invariant/weight_layout.py (#10266, #10958).
"""

import torch

from cudnn._buffer_utils import check_buffers_disjoint
from cudnn._tupledict import TupleDict
from cudnn.quantize.batch_invariant import layout

from . import spec
from ._bf16 import interleave_fc1
from .blocks.epilogue import GROUP


def _pair(values, name):
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError(f"{name} must be a pair (fc1, fc2)")
    return values


def _storage(t, name, device, alignment=16):
    if not t.is_contiguous() or t.device != device or t.is_neg() or t.is_conj():
        raise ValueError(f"{name} must be contiguous on {device} without negative or conjugate views")
    if device.type == "cuda" and t.data_ptr() % alignment:
        raise ValueError(f"{name} must have a {alignment}-byte aligned base address")


def _scale(value, name, count, device, prepared, *, scalar=False):
    if scalar and isinstance(value, torch.Tensor) and value.numel() == 1:
        value = value.reshape(1)
    if prepared:
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or value.shape != (count,):
            raise ValueError(f"prepared {name} must be a float32 [{count}] tensor")
        _storage(value, name, device, 4)
        return value.detach()
    if isinstance(value, torch.Tensor) and not value.is_floating_point():
        raise TypeError(f"{name} must be floating point")
    t = torch.as_tensor(value, dtype=torch.float32)
    if t.shape not in ((), (1,), (count,)):
        raise ValueError(f"{name} expected one value or [{count}]")
    t = t.detach().reshape(-1).expand(count).to(device=device, copy=True, memory_format=torch.contiguous_format)
    if not bool((torch.isfinite(t) & (t >= torch.finfo(torch.float32).tiny)).all()):
        raise ValueError(f"{name} must contain only finite positive normal FP32 values")
    return t


def _inverse(scale, supplied, name, prepared, *, scalar=False):
    if supplied is not None:
        return _scale(supplied, name, len(scale), scale.device, prepared, scalar=scalar)
    inv = scale.reciprocal()
    if scalar and not prepared and not bool((inv >= torch.finfo(torch.float32).tiny).all()):
        raise ValueError(f"{name} reciprocal is subnormal")
    return inv


def _reorder(t, gate_first, *, restore=False, inplace=False):
    # Byte views preserve all E4M3 encodings, including signed zeros, on CPU and CUDA.
    def reorder(x):
        if not restore:
            return interleave_fc1(x, gate_first=gate_first)
        e, rows, width = x.shape
        pairs = x.reshape(e, rows // (2 * GROUP), 2, GROUP, width)
        up, gate = pairs.unbind(2)
        return torch.cat((gate, up) if gate_first else (up, gate), dim=1).reshape_as(x)

    raw = t.view(torch.uint8)
    if inplace:
        # The scratch space for a large checkpoint is bounded by one expert.
        for expert in raw.split(1):
            expert.copy_(reorder(expert))
        return t
    return reorder(raw).view(t.dtype)


def _blocks(t, name, pair, e, rows, k, device, prepared, gated=False, gate_first=False):
    dtype = torch.float8_e4m3fn if pair.scaled else getattr(torch, "float8_e8m0fnu", torch.uint8)
    if not isinstance(t, torch.Tensor) or t.dtype not in (torch.uint8, dtype) or t.is_neg():
        raise TypeError(f"{name} must contain uint8 or {dtype} scale bytes without a negative view")
    size = pair.sf_numel(rows, k)
    shape = (e, size) if prepared else (e, rows, k // pair.block)
    if t.shape != shape:
        raise ValueError(f"{name} expected shape {shape}, got {tuple(t.shape)}")
    if prepared:
        _storage(t, name, device)
        return t.detach().view(torch.uint8)
    linear = t.detach().to(device).view(torch.uint8)
    if gated:
        linear = _reorder(linear, gate_first)
    return linear


def _reuse_scales(scales, out, fc1, fc2, inplace, pair):
    # Plan all writes first. Linear block scales scatter directly into the caller's
    # buffers so reloading experts does not allocate another pair of padded scales.
    writers, readers, copies = [], [], []
    (writers if inplace else readers).append(("fc1", fc1))
    readers.append(("fc2", fc2))
    for name, src in scales.items():
        readers.append((name, src))
        shape, indices = src.shape, None
        if src.ndim == 3:
            e, rows, blocks = src.shape
            k = blocks * pair.block
            shape = (e, pair.sf_numel(rows, k))
            indices = layout._offsets(rows, k, pair.block, "128x4", src.device).reshape(1, -1).expand(e, -1)
        if out is None:
            if indices is None:
                continue
            dst = torch.empty(shape, device=src.device, dtype=src.dtype)
        else:
            dst = getattr(out, name, None)
            if not isinstance(dst, torch.Tensor) or dst.shape != shape or dst.dtype != src.dtype or dst.requires_grad:
                raise ValueError(f"out.{name} must be a writable {src.dtype} tensor of shape {tuple(shape)}")
            _storage(dst, f"out.{name}", src.device, 16 if src.dtype == torch.uint8 else 4)
        if indices is not None or dst.data_ptr() != src.data_ptr():
            writers.append((f"out.{name}", dst))
            copies.append((dst, src, indices))
        scales[name] = dst
    if not torch.is_inference_mode_enabled() and any(t.is_inference() for _, t in writers):
        raise ValueError("inference tensors can only be updated in inference mode")
    if writers:
        check_buffers_disjoint(writers, readers, what="checkpoint updates")
    for dst, src, indices in copies:
        if indices is None:
            dst.copy_(src)
        else:
            dst.zero_().scatter_(1, indices, src.flatten(1))


def prepare_checkpoint(
    fc1,
    fc2,
    recipe,
    checkpoint_layout,
    device,
    *,
    gated,
    act,
    params,
    gate_first,
    inplace,
    out,
    weight_scales,
    input_scales,
    block_scales,
    hidden_states_scale_global,
    intermediate_scale_global,
    intermediate,
    intermediate_scales,
    intermediate_scales_inv,
):
    from .api_fp4 import MXFP4, MXFP4W8A, NVFP4, MoEWeightsFp4
    from .api_fp8 import MoEWeightsE4M3, check_shape_e4m3

    if checkpoint_layout not in ("linear", "prepared"):
        raise ValueError("checkpoint_layout must be 'linear' or 'prepared'")
    prepared = checkpoint_layout == "prepared"
    if not all(isinstance(x, bool) for x in (gated, gate_first, inplace)):
        raise TypeError("gated, gate_first and inplace must be bool")
    if prepared and (inplace or gate_first):
        raise ValueError("prepared weights already have their final layout, omit inplace and gate_first")
    if gate_first and not gated:
        raise ValueError("gate_first requires gated=True")
    act = act if act is not None else ("silu" if gated else "relu2")
    key = spec.params_key(params)
    nparams = len(spec.ACT_PARAMS.get(act, ()))
    required = 1 if act in ("situ", "powlu") else nparams
    if act not in (spec.ACTS if gated else spec.UNGATED_ACTS) or len(key) != nparams or any(v is None for v in key[:required]):
        raise ValueError(f"invalid activation {act!r} or activation_params {key!r} for gated={gated}")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    fp8 = recipe == "fp8_per_tensor"
    dtype = torch.float8_e4m3fn if fp8 else torch.uint8
    if fc1.dtype != dtype or fc2.dtype != dtype or fc1.is_neg() or fc2.is_neg():
        raise TypeError(f"{recipe} checkpoint fc1 and fc2 must be {dtype} without negative views")
    e, rows, width = fc1.shape
    h = width if fp8 else 2 * width
    i = rows // 2 if gated else rows
    if fc2.shape != (e, h, i if fp8 else i // 2):
        raise ValueError(f"fc2 shape {tuple(fc2.shape)} does not match fc1 {tuple(fc1.shape)}")
    alignment = 16
    pair = None
    scales = {}
    if fp8:
        check_shape_e4m3(h, i, e)
        if block_scales is not None:
            raise ValueError("block_scales do not apply to fp8_per_tensor")
        if out is not None and not isinstance(out, MoEWeightsE4M3):
            raise ValueError("out must be a previously prepared FP8 pack")
        w1, w2 = _pair(weight_scales, "weight_scales")
        x, inter = _pair(input_scales, "input_scales")
        scales["s_w1"] = _scale(w1, "weight_scales[0]", e, device, prepared)
        scales["s_w2"] = _scale(w2, "weight_scales[1]", e, device, prepared)
        scales["s_x"] = _scale(x, "input_scales[0]", 1, device, prepared, scalar=True)
        scales["s_inter"] = _scale(inter, "input_scales[1]", 1, device, prepared, scalar=True)
        scales["m_x"] = _inverse(scales["s_x"], hidden_states_scale_global, "hidden_states_scale_global", prepared, scalar=True)
        scales["m_inter"] = _inverse(scales["s_inter"], intermediate_scale_global, "intermediate_scale_global", prepared, scalar=True)
    else:
        if input_scales is not None:
            raise ValueError("input_scales applies only to fp8_per_tensor")
        pair = {"nvfp4": NVFP4, "mxfp4": MXFP4, "mxfp4_mxfp8": MXFP4W8A}[recipe]
        in_fmt = None
        if pair.mixed and device.type == "cuda":
            from .api_mxfp4w8a import mx_class_of

            in_fmt = mx_class_of(device)
            if in_fmt == "mxfp4w8a":
                alignment = 32
        pair.check_shape(h, i, e, gated=gated, in_fmt=in_fmt)
        if out is not None and (not isinstance(out, MoEWeightsFp4) or out.pair != pair or out.intermediate != intermediate):
            raise ValueError("out must match the FP4 recipe and intermediate")
        if intermediate not in ("static", "per_token") or (
            intermediate != "static" and (intermediate_scales is not None or intermediate_scales_inv is not None)
        ):
            raise ValueError("intermediate scales require intermediate='static'")
        if pair.scaled:
            w1, w2 = _pair(weight_scales, "weight_scales")
            scales["w1_alpha"] = _scale(w1, "weight_scales[0]", e, device, prepared)
            scales["w2_alpha"] = _scale(w2, "weight_scales[1]", e, device, prepared)
            if intermediate == "static":
                if intermediate_scales is None:
                    intermediate_scales = torch.ones(e, dtype=torch.float32, device=device)
                scales["gs2"] = _scale(intermediate_scales, "intermediate_scales", e, device, prepared)
                scales["inv2"] = _inverse(scales["gs2"], intermediate_scales_inv, "intermediate_scales_inv", prepared)
        elif weight_scales is not None:
            raise ValueError("MXFP4 checkpoints take block_scales only")
        s1, s2 = _pair(block_scales, "block_scales")
        scales["w1_sf"] = _blocks(s1, "block_scales[0]", pair, e, rows, h, device, prepared, gated, gate_first)
        scales["w2_sf"] = _blocks(s2, "block_scales[1]", pair, e, h, i, device, prepared)

    if not prepared and not inplace:
        fc1 = fc1.to(device)
        fc1 = _reorder(fc1, gate_first) if gated else fc1.contiguous()
    if not prepared:
        fc2 = fc2.to(device).contiguous()
    _storage(fc1, "fc1", device, alignment)
    _storage(fc2, "fc2", device, alignment)
    _reuse_scales(scales, out, fc1, fc2, inplace, pair)
    if inplace and gated:
        _reorder(fc1, gate_first, inplace=True)
    if fp8:
        return MoEWeightsE4M3(fc1, fc2, gated=gated, act=act, params=key, **scales)
    return MoEWeightsFp4(pair, w1=fc1, w2=fc2, hidden_size=h, intermediate_size=i, gated=gated, act=act, params=key, intermediate=intermediate, **scales)


@torch.no_grad()
def restore(fc1, fc2, gated, gate_first, inplace, pair=None, block_scales=None):
    if not isinstance(gate_first, bool) or not isinstance(inplace, bool) or (gate_first and not gated):
        raise ValueError("inplace and gate_first must be bool, and gate_first requires gated weights")
    if inplace:
        readers = [("fc2", fc2)]
        if block_scales is not None:
            readers.extend([("w1_sf", block_scales[0]), ("w2_sf", block_scales[1])])
        check_buffers_disjoint([("fc1", fc1)], readers, what="in-place restores")
    extras = {}
    if pair is not None:
        e, rows, width = fc1.shape
        h = 2 * width
        i = rows // 2 if gated else rows

        def linear(sf, n, k):
            idx = layout._offsets(n, k, pair.block, "128x4", sf.device)
            return sf.index_select(1, idx.flatten()).reshape(e, n, k // pair.block)

        s1 = linear(block_scales[0], rows, h)
        s2 = linear(block_scales[1], h, i)
        extras["block_scales"] = (_reorder(s1, gate_first, restore=True) if gated else s1, s2)
    if gated:
        fc1 = _reorder(fc1, gate_first, restore=True, inplace=inplace)
    elif not inplace:
        fc1 = fc1.clone()
    return TupleDict(fc1=fc1, fc2=fc2, **extras)
