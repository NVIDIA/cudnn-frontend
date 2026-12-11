# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shape-generic, unsplit unit-stride convolution data gradient for SM100/SM103."""

from math import prod

import cudnn
from cudnn.engines.base import BaseEngine
from cudnn.frost.device import current_device
from .checks import (
    DENSE_CUTEDSL_MIN_VERSION,
    _check_3d_conv_geometry,
    _check_5d_inputs,
    _check_channels_last_3d_layout,
    _check_conv_coord_bounds,
    _check_conv_mode,
    _check_cutedsl,
    _check_dense_grad_storage,
    _check_epilogue_op,
    _check_filter_offset_limit,
    _check_fp32_conv_and_epilogue,
    _check_matching_channels,
    _check_output_shapes,
    _check_sm100,
    _check_tma_tensor_bounds,
)
from .graph_analyzer import analyze_dgrad
from .utils import (
    _CUTLASS_STORAGE_DTYPES,
    _DenseConvPlan,
    _ONE,
    _ZERO,
    _register_engines,
    _storage_dtype_name,
    _tuple_param,
    _validate_knobs,
)


def fixed_knobs():
    k = cudnn.knob_type
    return {k.TILE_M: 128, k.TILE_N: 128, k.TILEK: 128, k.CTA_GROUP: 1, k.STAGES: 6}


class _DgradPlan(_DenseConvPlan):
    def __init__(self, artifact, analysis, device):
        roles = ("dY", "W", "dX") + (("aux",) if analysis.aux is not None else ())
        tensors = (analysis.loss, analysis.weight, analysis.dx) + ((analysis.aux,) if analysis.aux is not None else ())
        super().__init__("frost_conv_dgrad", artifact, analysis.conv_node, roles, tensors, device)

    def execute(self, graph, pack, ctx):
        operands = self._validate_operands(pack, launch_device=current_device())
        stream = self._launch_stream(ctx)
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
        _check_fp32_conv_and_epilogue(self.name, a, "DX")
        names = _check_dense_grad_storage(
            self.name,
            tensors,
            (a.loss, a.weight),
            dtype_message="frost_conv_dgrad requires matching FP16/BF16/FP32/FP8 dY and W and a supported dX/aux dtype",
        )
        _check_epilogue_op(self.name, a.epilogue, a.epilogue_attrs, binary=a.aux is not None)

        pre = _tuple_param(a.conv_node, "pre_padding", _ZERO)
        post = _tuple_param(a.conv_node, "post_padding", _ZERO)
        dilation = _tuple_param(a.conv_node, "dilation", _ONE)
        expected = _check_3d_conv_geometry(a.conv_node, a.dx, a.weight, unit_stride=True, reversed_im2col=True, owner=self.name)
        _check_filter_offset_limit(self.name, a.weight, dilation)
        _check_output_shapes(expected, (("dY", a.loss),))

        _check_conv_coord_bounds(self.name, a.dx.dim[2:], pre, post, dilation, bound_pads=pre)
        m_total = prod((a.dx.dim[0], *a.dx.dim[2:]))
        m_padded = ((m_total + 127) // 128) * 128
        if m_padded >= 2**31 or (m_padded // 64) * ((a.dx.dim[1] + 31) // 32) >= 2**31 or prod(a.weight.dim[2:]) * ((a.weight.dim[0] + 15) // 16) >= 2**31:
            raise NotImplementedError("frost_conv_dgrad exceeds Int32 reduction/scheduler bounds")
        _check_tma_tensor_bounds(self.name, tensors, names)
        return a

    def knobs_to_public(self, knobs):
        return self.knobs_from_public(knobs or {})

    def knobs_from_public(self, public):
        k = cudnn.knob_type
        domains = {k.TILE_M: (64, 128), k.TILE_N: range(32, 257, 32), k.TILEK: (64, 128), k.CTA_GROUP: (1, 2), k.STAGES: range(2, 7)}
        return _validate_knobs(self.name, public, fixed_knobs(), domains)

    def build_plan(self, graph, plan, ctx=None):
        knobs = self.knobs_to_public(plan.knobs)
        a = self.check_support(graph)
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
    return _register_engines((FrostConvDgradEngine,), ids)
