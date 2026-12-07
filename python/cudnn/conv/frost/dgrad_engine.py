# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shape-generic, unsplit unit-stride convolution data gradient for SM100/SM103."""

from math import prod

import cudnn
import cutlass
from cuda.bindings import driver as cuda
from cudnn.engines.base import BaseEngine, CompiledPlan, require_stream
from cudnn.frost.buffers import reordering_name as _reordering_name
from cudnn.frost.device import current_device
from .checks import (
    DENSE_CUTEDSL_MIN_VERSION,
    _check_cutedsl,
    _check_sm100,
    _check_5d_inputs,
    _check_channels_last_3d_layout,
    _check_conv_mode,
    _check_matching_channels,
    _check_fp32_compute_type,
    _check_output_shapes,
)
from .graph_analyzer import analyze_dgrad
from .utils import _tuple_param, _ZERO, _ONE, _channels_last_3d_stride, _expected_output_shape, _storage_dtype_name, _CUTLASS_STORAGE_DTYPES


def fixed_knobs():
    k = cudnn.knob_type
    return {k.TILE_M: 128, k.TILE_N: 128, k.TILEK: 128, k.CTA_GROUP: 1, k.STAGES: 6}


class _DgradPlan(CompiledPlan):
    takes_variant_pack = True

    def __init__(self, artifact, analysis, device):
        self._compiled = artifact
        self._roles = ("dY", "W", "dX") + (("aux",) if analysis.aux is not None else ())
        self._tensors = (analysis.loss, analysis.weight, analysis.dx) + ((analysis.aux,) if analysis.aux is not None else ())
        self._shapes = tuple(tuple(t.dim) for t in self._tensors)
        self._device = device
        self._indices = None
        self._dtypes = tuple(_storage_dtype_name(t.data_type) for t in self._tensors)
        self._geometry = tuple(
            tuple(cutlass.Int32(v) for v in _tuple_param(analysis.conv_node, name, default))
            for name, default in (("pre_padding", _ZERO), ("post_padding", _ZERO), ("stride", _ONE), ("dilation", _ONE))
        )

    def execute(self, graph, pack, ctx):
        if current_device() != self._device:
            raise ValueError("frost_conv_dgrad: execution device differs from plan device")
        if self._indices is None:
            self._indices = [pack.index_of(t.uid) for t in self._tensors]
        operands = pack.operands(self._indices)
        for role, operand, shape, dtype in zip(self._roles, operands, self._shapes, self._dtypes):
            if tuple(operand.shape) != shape or tuple(operand.stride()) != _channels_last_3d_stride(shape):
                raise ValueError(f"frost_conv_dgrad: {role} must match the declared compact channels-last shape and stride")
            if operand.dtype != dtype or operand.data_ptr() % 16:
                raise ValueError(f"frost_conv_dgrad: {role} requires {dtype} storage and 16-byte alignment")
        stream = cuda.CUstream(require_stream(ctx.stream, "frost_conv_dgrad"))
        views = [v.permute(0, 2, 3, 4, 1) for v in operands]
        self._compiled(*views[:3], stream, *self._geometry, *views[3:])


class FrostConvDgradEngine(BaseEngine):
    name = "frost_conv_dgrad"
    behavior_notes = (cudnn.behavior_note.RUNTIME_COMPILATION,)

    def check_support(self, graph):
        a = analyze_dgrad(graph)
        _check_cutedsl(self.name, DENSE_CUTEDSL_MIN_VERSION)
        _check_sm100()
        tensors = (("dY", a.loss), ("W", a.weight), ("dX", a.dx)) + ((("aux", a.aux),) if a.aux is not None else ())

        _check_5d_inputs(tensors)
        _check_channels_last_3d_layout(tensors)
        _check_matching_channels(a.dx, a.weight)
        if a.loss.dim[1] != a.weight.dim[0]:
            raise NotImplementedError(f"frost_conv_dgrad: loss/filter output channels differ ({a.loss.dim[1]} vs {a.weight.dim[0]})")
        if a.aux is not None and tuple(a.aux.dim) != tuple(a.dx.dim):
            raise NotImplementedError(f"frost_conv_dgrad: aux shape {tuple(a.aux.dim)} must match dX shape {tuple(a.dx.dim)}")
        _check_conv_mode(a.conv_node)
        _check_fp32_compute_type(a.context)
        if a.conv_node.compute_data_type not in (None, cudnn.data_type.FLOAT):
            raise NotImplementedError("frost_conv_dgrad requires FP32 accumulation")
        names = tuple(_storage_dtype_name(t.data_type) for _, t in tensors)
        if any(name is None for name in names) or a.loss.data_type != a.weight.data_type:
            raise NotImplementedError("frost_conv_dgrad requires matching FP16/BF16/FP32/FP8 dY and W and a supported dX/aux dtype")
        if any(_reordering_name(t) is not None for _, t in tensors):
            raise NotImplementedError("frost_conv_dgrad does not support reordered storage")
        for (role, tensor), name in zip(tensors, names):
            bits = _CUTLASS_STORAGE_DTYPES[name].width
            if tensor.dim[1] % (128 // bits):
                raise NotImplementedError(f"frost_conv_dgrad: {role} channel-row pitch must be 16-byte aligned")
        if a.epilogue_node is not None:
            if a.context.intermediate_data_type != cudnn.data_type.FLOAT or a.conv_node.outputs["DX"].data_type != cudnn.data_type.FLOAT:
                raise NotImplementedError("frost_conv_dgrad requires an FP32 intermediate for an epilogue")
            if a.epilogue_node.compute_data_type not in (None, cudnn.data_type.FLOAT):
                raise NotImplementedError("frost_conv_dgrad requires FP32 epilogue compute")
        from .templates.epilogue import get_backward_epilogue_op, get_epilogue_op
        from cutlass.testing import CantImplementError

        try:
            if a.aux is not None:
                get_backward_epilogue_op(a.epilogue, a.epilogue_attrs)
            else:
                get_epilogue_op(a.epilogue, a.epilogue_attrs)
        except (CantImplementError, KeyError) as exc:
            raise NotImplementedError(f"frost_conv_dgrad: {exc}") from exc

        pre = _tuple_param(a.conv_node, "pre_padding", _ZERO)
        post = _tuple_param(a.conv_node, "post_padding", _ZERO)
        stride = _tuple_param(a.conv_node, "stride", _ONE)
        dilation = _tuple_param(a.conv_node, "dilation", _ONE)
        if any(len(value) != 3 for value in (pre, post, stride, dilation)):
            raise NotImplementedError("frost_conv_dgrad requires three spatial convolution parameters")
        if any(value < 0 for value in (*pre, *post)):
            raise NotImplementedError("frost_conv_dgrad requires non-negative padding")
        if any(value <= 0 for value in (*stride, *dilation)):
            raise NotImplementedError("frost_conv_dgrad requires positive stride and dilation")
        if stride != _ONE:
            raise NotImplementedError(f"frost_conv_dgrad requires unit spatial stride (1, 1, 1); got {stride}")
        if any((extent - 1) * value > 31 for extent, value in zip(a.weight.dim[2:], dilation)):
            raise NotImplementedError("frost_conv_dgrad requires dilated filter offsets (filter_extent - 1) * dilation at most 31")
        for filter_extent, lower_pad, upper_pad, dilation_extent in zip(a.weight.dim[2:], pre, post, dilation):
            lower_corner = lower_pad - (filter_extent - 1) * dilation_extent
            upper_corner = -upper_pad
            if not (-16 <= lower_corner <= 15 and -16 <= upper_corner <= 15):
                raise NotImplementedError(
                    f"frost_conv_dgrad requires rank-5 im2col TMA filter-window corners in [-16, 15]; got ({lower_corner}, {upper_corner})"
                )
        expected = _expected_output_shape(a.dx.dim, a.weight.dim, pre, post, stride, dilation)
        if any(extent <= 0 for extent in expected):
            raise NotImplementedError(f"frost_conv_dgrad: convolution parameters produce invalid output shape {expected}")
        _check_output_shapes(expected, (("dY", a.loss),))

        if any(v >= 2**31 for v in (*dilation, *pre, *post)) or any(extent + pad >= 2**31 for extent, pad in zip(a.dx.dim[2:], pre)):
            raise NotImplementedError("frost_conv_dgrad exceeds Int32 convolution-coordinate bounds")
        m_total = prod((a.dx.dim[0], *a.dx.dim[2:]))
        m_padded = ((m_total + 127) // 128) * 128
        if m_padded >= 2**31 or (m_padded // 64) * ((a.dx.dim[1] + 31) // 32) >= 2**31 or prod(a.weight.dim[2:]) * ((a.weight.dim[0] + 15) // 16) >= 2**31:
            raise NotImplementedError("frost_conv_dgrad exceeds Int32 reduction/scheduler bounds")
        for (_, tensor), name in zip(tensors, names):
            if any(v >= 2**31 for v in tensor.dim) or any(v * (_CUTLASS_STORAGE_DTYPES[name].width // 8) >= 2**40 for v in tensor.stride):
                raise NotImplementedError("frost_conv_dgrad exceeds tensor-map dimensions or strides")

    def knobs_to_public(self, knobs):
        return self.knobs_from_public(knobs or {})

    def knobs_from_public(self, public):
        k = cudnn.knob_type
        domains = {k.TILE_M: (64, 128), k.TILE_N: range(32, 257, 32), k.TILEK: (64, 128), k.CTA_GROUP: (1, 2), k.STAGES: range(2, 7)}
        if any(key not in domains or type(value) is not int or value not in domains[key] for key, value in public.items()):
            raise ValueError("frost_conv_dgrad: unsupported configuration or knob")
        return fixed_knobs() | public

    def build_plan(self, graph, plan, ctx=None):
        knobs = self.knobs_to_public(plan.knobs)
        a = analyze_dgrad(graph)
        self.check_support(graph)
        # Load compiler primitives only after the DSL version/support gate.
        from .templates.sm100_conv_dgrad import compile
        from .tile_config import ConvTileConfig

        k = cudnn.knob_type
        config = ConvTileConfig(knobs[k.TILE_M], knobs[k.TILE_N], knobs[k.TILEK], knobs[k.CTA_GROUP])
        ab_dtype = _CUTLASS_STORAGE_DTYPES[_storage_dtype_name(a.loss.data_type)]
        output_dtype = _CUTLASS_STORAGE_DTYPES[_storage_dtype_name(a.dx.data_type)]
        aux_dtype = None if a.aux is None else _CUTLASS_STORAGE_DTYPES[_storage_dtype_name(a.aux.data_type)]
        return _DgradPlan(
            compile(ab_dtype, output_dtype, config, a.epilogue, a.epilogue_attrs, knobs[k.STAGES], aux_dtype=aux_dtype),
            a,
            current_device(),
        )


def FrostConvDgradEngines(ids: dict[str, int]) -> list[BaseEngine]:
    """The data-gradient engines the manifest asked for, with assigned ids."""
    out = []
    for cls in (FrostConvDgradEngine,):
        if cls.name in ids:
            engine = cls()
            engine.engine_id = ids[cls.name]
            out.append(engine)
    return out
