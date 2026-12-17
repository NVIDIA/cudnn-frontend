# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shape-generic convolution weight gradient for SM100/SM103."""

from math import prod

import cudnn
from cudnn.engines.base import BaseEngine
from cudnn.frost.buffers import DTYPE_ITEMSIZE, ceil_div as _ceil_div
from cudnn.frost.device import current_device
from cudnn.frost.workspace import Workspace, align_up, check_workspace_device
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
from .graph_analyzer import analyze_wgrad
from .tile_config import ConvTileConfig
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
from .wgrad_heuristics import _MAX_SPLIT_K, _max_reduction_length


def fixed_knobs():
    k = cudnn.knob_type
    return {k.TILE_M: 128, k.TILE_N: 128, k.TILEK: 128, k.CTA_GROUP: 1, k.STAGES: 6, k.SPLIT_K_SLC: 1}


class _WgradPlan(_DenseConvPlan):
    def __init__(self, artifact, analysis, device):
        super().__init__(
            "frost_conv_wgrad",
            artifact,
            analysis.conv_node,
            ("X", "dY", "dW"),
            (analysis.image, analysis.loss, analysis.weight),
            device,
        )

    def execute(self, graph, pack, ctx):
        operands = self._validate_operands(pack, launch_device=current_device())
        stream = self._launch_stream(ctx)
        self._compiled(*(v.permute(0, 2, 3, 4, 1) for v in operands), stream, *self._geometry)


class _SplitKWgradPlan(_WgradPlan):
    def __init__(self, artifact, analysis, device, split_k_slices: int):
        super().__init__(artifact, analysis, device)
        k, c, t, r, s = self._shapes[2]
        self._partials_shape = (int(split_k_slices), k, t * r * s, c)
        self._workspace_bytes = align_up(prod(self._partials_shape) * 4)

    def get_workspace_size(self) -> int:
        return self._workspace_bytes

    def execute(self, graph, pack, ctx):
        operands = self._validate_operands(pack, launch_device=current_device())
        workspace = Workspace.over(pack, self._workspace_bytes, "frost_conv_wgrad")
        check_workspace_device(ctx.workspace, pack.workspace, self._device, "frost_conv_wgrad")
        start = pack.workspace
        end = start + self._workspace_bytes
        for role, operand, shape, dtype in zip(self._roles, operands, self._shapes, self._dtypes):
            operand_start = operand.data_ptr()
            operand_end = operand_start + prod(shape) * DTYPE_ITEMSIZE[dtype]
            if start < operand_end and operand_start < end:
                raise ValueError(f"frost_conv_wgrad: workspace must not overlap {role}")
        stream = self._launch_stream(ctx)
        self._compiled(
            *(v.permute(0, 2, 3, 4, 1) for v in operands),
            workspace.view(0, "float32", self._partials_shape),
            stream,
            *self._geometry,
        )


class FrostConvWgradEngine(BaseEngine):
    name = "frost_conv_wgrad"
    behavior_notes = (cudnn.behavior_note.RUNTIME_COMPILATION,)

    def check_support(self, graph):
        a = analyze_wgrad(graph)
        _check_cutedsl(self.name, DENSE_CUTEDSL_MIN_VERSION)
        _check_sm100()
        tensors = (("X", a.image), ("dY", a.loss), ("dW", a.weight))

        _check_5d_inputs(tensors)
        _check_channels_last_3d_layout(tensors)
        _check_matching_channels(a.image, a.weight)
        _check_conv_mode(a.conv_node)
        _check_fp32_conv_and_epilogue(self.name, a, "DW")
        names = _check_dense_grad_storage(
            self.name,
            tensors,
            (a.image, a.loss),
            dtype_message="frost_conv_wgrad requires matching FP16/BF16/FP32/FP8 X and dY and a supported dW dtype",
        )
        _check_epilogue_op(self.name, a.epilogue, a.epilogue_attrs)

        dilation = _tuple_param(a.conv_node, "dilation", _ONE)
        expected = _check_3d_conv_geometry(a.conv_node, a.image, a.weight)
        _check_filter_offset_limit(self.name, a.weight, dilation)
        _check_output_shapes(expected, (("dY", a.loss),))
        pre = _tuple_param(a.conv_node, "pre_padding", _ZERO)
        post = _tuple_param(a.conv_node, "post_padding", _ZERO)
        _check_conv_coord_bounds(self.name, a.image.dim[2:], pre, post, dilation, bound_pads=post)
        length = prod((expected[0], *expected[2:]))
        max_reduction_length = _max_reduction_length(a.weight.data_type)
        min_splits = max(1, _ceil_div(length + 1, max_reduction_length))
        if min_splits > _MAX_SPLIT_K:
            raise NotImplementedError(
                f"frost_conv_wgrad requires per-slice reduction length < {max_reduction_length} within {_MAX_SPLIT_K} splits; got N*Z*P*Q={length}"
            )
        # Device coordinates and the scheduler use signed Int32. TMA dimensions
        # and byte strides also have finite descriptor fields; reject before JIT.
        trs = prod(a.weight.dim[2:])
        if min_splits * trs * ((a.weight.dim[0] + 63) // 64) * ((a.image.dim[1] + 31) // 32) >= 2**31:
            raise NotImplementedError("frost_conv_wgrad exceeds Int32 reduction/scheduler bounds")
        if min_splits > 1 and (trs >= 2**31 or min_splits * prod(a.weight.dim) * 4 >= 2**40):
            raise NotImplementedError("frost_conv_wgrad exceeds tensor-map dimensions or strides")
        _check_tma_tensor_bounds(self.name, tensors, names)
        return a, length

    def knobs_to_public(self, knobs):
        return self.knobs_from_public(knobs or {})

    def knobs_from_public(self, public):
        k = cudnn.knob_type
        domains = {
            k.TILE_M: (64, 128),
            k.TILE_N: range(32, 257, 32),
            k.TILEK: (64, 128, 256),
            k.CTA_GROUP: (1, 2),
            k.STAGES: range(2, 7),
            k.SPLIT_K_SLC: range(1, _MAX_SPLIT_K + 1),
        }
        return _validate_knobs(self.name, public, fixed_knobs(), domains)

    def build_plan(self, graph, plan, ctx=None):
        knobs = self.knobs_to_public(plan.knobs)
        a, length = self.check_support(graph)
        max_reduction_length = _max_reduction_length(a.weight.data_type)
        k = cudnn.knob_type
        split_k_slices = knobs[k.SPLIT_K_SLC]
        ab_dtype = _CUTLASS_STORAGE_DTYPES[_storage_dtype_name(a.image.data_type)]
        output_dtype = _CUTLASS_STORAGE_DTYPES[_storage_dtype_name(a.weight.data_type)]
        # Load compiler primitives only after the DSL version/support gate.

        config = ConvTileConfig(knobs[k.TILE_M], knobs[k.TILE_N], knobs[k.TILEK], knobs[k.CTA_GROUP])
        tile_k = config.cta_tile_k(ab_dtype.width)
        reduction_tiles = _ceil_div(length, tile_k)
        if split_k_slices > reduction_tiles:
            raise NotImplementedError(f"frost_conv_wgrad: split_k_slices={split_k_slices} exceeds reduction tiles {reduction_tiles}")
        tiles_per_split, tiles_rem = divmod(reduction_tiles, split_k_slices)
        slice_length = min(length, (tiles_per_split + min(1, tiles_rem)) * tile_k)
        if slice_length >= max_reduction_length:
            raise NotImplementedError(
                f"frost_conv_wgrad requires per-slice reduction length < {max_reduction_length}; "
                f"got {slice_length} (N*Z*P*Q={length}, split_k_slices={split_k_slices})"
            )
        trs = prod(a.weight.dim[2:])
        if split_k_slices * trs * ((a.weight.dim[0] + 63) // 64) * ((a.image.dim[1] + 31) // 32) >= 2**31:
            raise NotImplementedError("frost_conv_wgrad exceeds Int32 reduction/scheduler bounds")
        if split_k_slices == 1:
            from .templates.sm100_conv_wgrad import compile

            return _WgradPlan(compile(ab_dtype, output_dtype, config, a.epilogue, a.epilogue_attrs, knobs[k.STAGES]), a, current_device())
        if trs >= 2**31 or split_k_slices * prod(a.weight.dim) * 4 >= 2**40:
            raise NotImplementedError("frost_conv_wgrad exceeds tensor-map dimensions or strides")
        from .templates.sm100_split_k_conv_wgrad import compile as compile_split_k

        return _SplitKWgradPlan(
            compile_split_k(ab_dtype, output_dtype, config, a.epilogue, a.epilogue_attrs, knobs[k.STAGES], split_k_slices),
            a,
            current_device(),
            split_k_slices,
        )


def FrostConvWgradEngines(ids: dict[str, int]) -> list[BaseEngine]:
    """The weight-gradient engines the manifest asked for, with assigned ids."""
    return _register_engines((FrostConvWgradEngine,), ids)
