# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The FROST convolution engine: JIT-compiled convolution for cuDNN graphs.

This first version intentionally serves one small envelope: a conv_fprop,
optionally followed by one unary epilogue, with FP32 accumulation and
channels-last 3D layouts. Dense and NVFP4 convolution use runtime geometry and
share compiled artifacts across graph plans with compatible tile configurations.
Each plan retains its own buffer declarations and validation.
"""

from math import prod

import cudnn
import cutlass
from cuda.bindings import driver as _cuda
from cudnn import behavior_note
from cudnn._device import pointer_device
from cudnn.engines.base import BaseEngine, CompiledPlan, ExecutionContext, PlanConfig, require_stream
from cudnn.frost import buffers
from cudnn.frost.workspace import Workspace, check_workspace_device
from cudnn.frost.device import current_device
from cudnn.conv.frost.graph_analyzer import AlphaScaleData, BetaResidualData, FpropGraph, analyze_fprop

from .checks import (
    BLOCK_SCALE_CUTEDSL_MIN_VERSION,
    DENSE_CUTEDSL_MIN_VERSION,
    _check_sm100,
    _check_cutedsl,
    _check_5d_inputs,
    _check_matching_channels,
    _check_conv_mode,
    _check_3d_conv_geometry,
    _check_dense_device_tensor,
    _check_dense_scalar,
    _check_dense_virtual_intermediates,
    _check_epilogue_op,
    _check_filter_offset_limit,
    _check_output_shapes,
    _check_alignment,
    _check_channels_last_3d_layout,
    _check_fp32_compute_type,
    _effective_dtype,
)
from cudnn.frost.buffers import (
    FP4_RUNTIME_DTYPES as _FP4_RUNTIME_DTYPES,
    ceil_div as _ceil_div,
    dense_span as _dense_span,
    logical_storage_bytes as _logical_storage_bytes,
    operand_storage_bytes as _operand_storage_bytes,
    reordering_name as _reordering_name,
    runtime_dtype_names as _runtime_dtype_names,
)
from .utils import (
    _BLOCK_SCALE_OUTPUT_SPECS,
    _CUTLASS_STORAGE_DTYPES,
    _HostScalarDescriptor,
    _ONE,
    _UNSET,
    _ZERO,
    _storage_dtype_name,
    _tuple_param,
    _channels_last_3d_stride,
    _host_scalar_descriptor,
    _physical_channel_shape,
    _read_host_fp32_scalar,
    _cutlass_block_scale_output_dtype,
)

_MISSING_DEVICE = object()


def _check_dense_workspace_device(buffer, ptr: int, expected_device: int) -> None:
    """Validate workspace CUDA residency and ordinal across DLPack, Python, and raw-pointer producers."""
    dl_device = getattr(buffer, "__dlpack_device__", None)
    if dl_device is not None:
        if tuple(dl_device()) != (2, expected_device):
            raise ValueError(f"frost_conv: workspace must be on CUDA device {expected_device}")
        return
    observed = getattr(buffer, "device", _MISSING_DEVICE)
    if observed is not _MISSING_DEVICE:
        if getattr(observed, "type", None) != "cuda" or getattr(observed, "index", None) != expected_device:
            raise ValueError(f"frost_conv: workspace must be on CUDA device {expected_device}")
        return
    check_workspace_device(buffer, ptr, expected_device, "frost_conv")


def _ranges_overlap(start_a: int, nbytes_a: int, start_b: int, nbytes_b: int) -> bool:
    return start_a < start_b + nbytes_b and start_b < start_a + nbytes_a


def _check_no_shape_overrides(graph: "pygraph") -> None:
    if getattr(graph, "_cpp_graph_kwargs", {}).get("is_override_shape_enabled", False):
        raise NotImplementedError("frost_conv: fixed-declaration engine does not support execute-time shape/stride overrides")


def _trailing_launch_args(*, has_alpha: bool, has_beta: bool, flags, alpha, beta, c_input) -> tuple:
    """Build trailing launch arguments matching templates.sm100_conv_fprop.compile()."""
    if has_beta:
        return (flags, alpha if has_alpha else None, beta, c_input)
    if has_alpha:
        return (flags, alpha)
    if flags is not None:
        return (flags,)
    return ()


class _Sm100FrostConvFpropPlan(CompiledPlan):
    """A convolution artifact and fixed graph bindings, with runtime geometry."""

    takes_variant_pack = True

    @staticmethod
    def check_support(analysis: FpropGraph) -> None:
        """Decline unsupported dense graphs before compilation, including unqualified C96 architectures."""
        _check_cutedsl("frost_conv dense convolution", DENSE_CUTEDSL_MIN_VERSION)
        _check_sm100()

        # The dense template writes its epilogue result straight to Y; it has no
        # path that emits a block-scale factor. Only the block-scale plan can fuse
        # a terminal quantize, and it is selected on the presence of dequantized
        # inputs, so a quantize without them has to be declined here rather than
        # silently dropped.
        if analysis.output_quantize_data is not None:
            raise NotImplementedError(
                "frost_conv: a fused block-scale quantize of the convolution output is only supported when both convolution "
                "inputs are supplied by block-scale dequantize nodes"
            )

        node = analysis.conv_node
        image, weight, output = analysis.image, analysis.weight, analysis.output
        alpha_scale = analysis.alpha_scale
        beta_residual = analysis.beta_residual
        residual = beta_residual.residual if beta_residual is not None else None

        device_tensors = (("image", image), ("weight", weight), ("Y", output))
        if residual is not None:
            device_tensors += (("C", residual),)
        for role, tensor in device_tensors:
            _check_dense_device_tensor(role, tensor)

        _check_5d_inputs(device_tensors)
        _check_matching_channels(image, weight)
        _check_conv_mode(node)
        expected_output = _check_3d_conv_geometry(node, image, weight)
        _check_filter_offset_limit("frost_conv", weight, _tuple_param(node, "dilation", _ONE))

        image_dt = _effective_dtype(image, analysis.context)
        weight_dt = _effective_dtype(weight, analysis.context)
        output_dt = _effective_dtype(output, analysis.context)
        image_dtype = _storage_dtype_name(image_dt)
        weight_dtype = _storage_dtype_name(weight_dt)
        output_dtype = _storage_dtype_name(output_dt)
        supported = ", ".join(sorted(_CUTLASS_STORAGE_DTYPES.keys()))
        if image_dtype is None:
            raise NotImplementedError(f"frost_conv: unsupported image dtype {image_dt}; supported dtypes: {supported}")
        if weight_dtype is None:
            raise NotImplementedError(f"frost_conv: unsupported weight dtype {weight_dt}; supported dtypes: {supported}")
        if image_dt != weight_dt:
            raise NotImplementedError(f"frost_conv requires image and weight to have the same dtype; got {image_dt} and {weight_dt}")
        if output_dtype is None:
            raise NotImplementedError(f"frost_conv: unsupported output dtype {output_dt}; supported dtypes: {supported}")
        if residual is not None:
            residual_dt = _effective_dtype(residual, analysis.context)
            if residual_dt != output_dt:
                raise NotImplementedError(f"frost_conv requires residual C to match output Y dtype; got {residual_dt} and {output_dt}")

        _check_alignment(
            image,
            weight,
            input_bits=8 * buffers.DTYPE_ITEMSIZE[image_dtype],
            output_bits=8 * buffers.DTYPE_ITEMSIZE[output_dtype],
            input_dtype=image_dtype,
            output_dtype=output_dtype,
        )
        # C need not fill the mainloop channel tile: TMA zero-fills a partial
        # final tile. The exception is BF16 C96 with K96 or K192, which the
        # template always schedules with its C96 variant; that variant is
        # qualified only for causal geometry without a unary epilogue.
        c96_family = image_dtype == output_dtype == "bfloat16" and image.dim[1] == 96 and weight.dim[0] in (96, 192)
        c96_causal = (
            c96_family
            and analysis.epilogue_node is None
            and analysis.epilogue == "identity"
            and tuple(weight.dim[2:]) == (3, 3, 3)
            and _tuple_param(node, "stride", _ONE) == _ONE
            and _tuple_param(node, "dilation", _ONE) == _ONE
            and _tuple_param(node, "pre_padding", _ZERO) in ((0, 1, 1), (1, 1, 1), (2, 1, 1))
            and _tuple_param(node, "post_padding", _ZERO) == (0, 1, 1)
        )
        if c96_causal and buffers.current_sm() != 100:
            raise NotImplementedError("frost_conv: BF16 C96 causal convolution is qualified only on SM100")
        if c96_family and not c96_causal:
            raise NotImplementedError(
                "frost_conv: BF16 C96 with K96 or K192 is qualified only for causal 3x3x3 convolution: pre-padding (0..2, 1, 1), "
                "post-padding (0, 1, 1), unit stride and dilation, and no epilogue"
            )

        output_shape_checks = (("output", output),)
        if residual is not None:
            output_shape_checks += (("C", residual),)
        _check_output_shapes(expected_output, output_shape_checks)

        if alpha_scale is not None:
            _check_dense_scalar("alpha", alpha_scale.alpha, analysis.context)
        if beta_residual is not None and beta_residual.beta is not None:
            _check_dense_scalar("beta", beta_residual.beta, analysis.context)

        binary_nodes = ()
        if alpha_scale is not None:
            binary_nodes += (alpha_scale.scale_node,)
        if beta_residual is not None:
            if beta_residual.scale_node is not None:
                binary_nodes += (beta_residual.scale_node,)
            binary_nodes += (beta_residual.add_node,)

        if node.compute_data_type not in (None, cudnn.data_type.FLOAT):
            raise NotImplementedError("frost_conv requires FP32 compute")
        for pw_node in binary_nodes:
            if pw_node.compute_data_type not in (None, cudnn.data_type.FLOAT):
                raise NotImplementedError("frost_conv requires FP32 pointwise compute")
            if pw_node.params.keys() != {"mode"} or pw_node.params.get("mode") not in ("mul", "scale", "add"):
                raise NotImplementedError(f"frost_conv: unsupported binary pointwise parameters {pw_node.params}")
        if analysis.epilogue_node is not None and analysis.epilogue_node.compute_data_type not in (None, cudnn.data_type.FLOAT):
            raise NotImplementedError("frost_conv requires FP32 unary epilogue compute")
        _check_fp32_compute_type(analysis.context)
        _check_epilogue_op("frost_conv", analysis.epilogue, analysis.epilogue_attrs)

        fused_nodes = (node,) + binary_nodes + ((analysis.epilogue_node,) if analysis.epilogue_node is not None else ())
        _check_dense_virtual_intermediates(fused_nodes, output, expected_output, analysis.context)

        _check_channels_last_3d_layout(device_tensors)

    def __init__(
        self,
        compiled,
        tensors,
        device: int,
        conv_params,
        *,
        alpha_scale: AlphaScaleData | None = None,
        beta_residual: BetaResidualData | None = None,
        context=None,
    ):
        """Retain immutable graph bindings, scalar descriptors, runtime convolution geometry, and workspace requirements."""
        self._conv_params = tuple(tuple(cutlass.Int32(v) for v in values) for values in conv_params)
        self._compiled = compiled
        self._has_alpha = alpha_scale is not None
        self._has_beta = beta_residual is not None
        self._alpha_spec = _host_scalar_descriptor("alpha", alpha_scale.alpha) if alpha_scale is not None else None
        if beta_residual is None:
            self._beta_spec = None
        elif beta_residual.beta is not None:
            self._beta_spec = _host_scalar_descriptor("beta", beta_residual.beta)
        else:
            # Implicit beta = 1.0 (conv + C) shares the explicit-beta compiled artifact.
            self._beta_spec = _HostScalarDescriptor("beta", uid=None, scalar_type=None, default_value=1.0)

        device_tensors = (*tensors, beta_residual.residual) if beta_residual is not None else tuple(tensors)
        self._roles = ("image", "weight", "Y", "C") if beta_residual is not None else ("image", "weight", "Y")
        self._tensors = device_tensors
        self._shapes = tuple(tuple(int(v) for v in t.dim) for t in device_tensors)
        self._strides = tuple(_channels_last_3d_stride(s) for s in self._shapes)
        self._dtypes = tuple(
            _storage_dtype_name((t.get_data_type() if hasattr(t, "get_data_type") else t.data_type) if context is None else _effective_dtype(t, context))
            for t in device_tensors
        )
        self._nbytes = tuple(prod(s) * buffers.DTYPE_ITEMSIZE[dt] for s, dt in zip(self._shapes, self._dtypes))
        self._prepared_slots = None
        self._device = int(device)
        self._workspace_bytes = int(getattr(compiled, "workspace_bytes", 0))

    def get_workspace_size(self) -> int:
        return self._workspace_bytes

    def _resolve_slots(self, variant_pack):
        """Prepare device and scalar operand slot indices once per UID ordering."""
        uids = getattr(variant_pack, "uids", None)
        if uids is not None:
            prepared = self._prepared_slots
            if prepared is not None and (prepared[0] is uids or prepared[0] == uids):
                return prepared[1], prepared[2], prepared[3]
            uid_to_index = {uid: i for i, uid in enumerate(uids)}
            try:
                device_indices = tuple(uid_to_index[tensor.uid] for tensor in self._tensors)
            except KeyError as exc:
                raise ValueError(f"frost_conv: tensor uid {exc} is bound by the kernel but is not an operand of this graph") from exc
            alpha_index = uid_to_index.get(self._alpha_spec.uid) if self._alpha_spec is not None and self._alpha_spec.uid is not None else None
            beta_index = uid_to_index.get(self._beta_spec.uid) if self._beta_spec is not None and self._beta_spec.uid is not None else None
            self._prepared_slots = (uids, device_indices, alpha_index, beta_index)
            return device_indices, alpha_index, beta_index
        try:
            device_indices = tuple(variant_pack.index_of(tensor.uid) for tensor in self._tensors)
        except KeyError as exc:
            raise ValueError(f"frost_conv: tensor uid {exc} is bound by the kernel but is not an operand of this graph") from exc
        alpha_index = variant_pack.index_of_uid.get(self._alpha_spec.uid) if self._alpha_spec is not None and self._alpha_spec.uid is not None else None
        beta_index = variant_pack.index_of_uid.get(self._beta_spec.uid) if self._beta_spec is not None and self._beta_spec.uid is not None else None
        return device_indices, alpha_index, beta_index

    def _resolve_scalars(self, variant_pack, *, alpha_index=_UNSET, beta_index=_UNSET) -> tuple[cutlass.Float32 | None, cutlass.Float32 | None]:
        alpha = _read_host_fp32_scalar(variant_pack, self._alpha_spec, "frost_conv", index=alpha_index) if self._alpha_spec is not None else None
        beta = _read_host_fp32_scalar(variant_pack, self._beta_spec, "frost_conv", index=beta_index) if self._beta_spec is not None else None
        return alpha, beta

    def _validate_execution(self, variant_pack, ctx: ExecutionContext):
        """Validate device, overrides, operands, aliases, workspace, and host scalars before any launch."""
        if ctx.context is not None:
            raise ValueError("frost_conv takes no execution context")
        # The compiled artifact bakes in device properties (max active clusters), so it
        # cannot be launched on a device other than the one it was built for.
        launch_device = current_device()
        if launch_device != self._device:
            raise ValueError(f"frost_conv: plan was built for cuda:{self._device}, but execute would launch on cuda:{launch_device}")
        if getattr(variant_pack, "overridden", ()):
            raise ValueError("frost_conv: execute-time shape and stride overrides are not supported")

        indices, alpha_index, beta_index = self._resolve_slots(variant_pack)

        native = getattr(variant_pack, "native", None)
        ptrs = []
        if native is not None:
            for role, index, required_bytes in zip(self._roles, indices, self._nbytes):
                if not native.is_filled(index):
                    raise ValueError(f"frost_conv: missing device buffer for {role}")
                ptr = int(native.pointer(index))
                if not ptr:
                    raise ValueError(f"frost_conv: {role} must have a non-null device pointer")
                if ptr % 16:
                    raise ValueError(f"frost_conv: {role} must be 16-byte aligned")
                observed = variant_pack.observed_bytes(index)
                if 0 <= observed < required_bytes:
                    raise ValueError(f"frost_conv: {role} requires {required_bytes} bytes of device storage; got {observed}")
                kind, ordinal = variant_pack.observed_device(index)
                if kind == -1:
                    try:
                        resolved_dev = pointer_device(ptr)
                    except RuntimeError as exc:
                        raise ValueError(f"frost_conv: {role} device residency could not be verified") from exc
                    if resolved_dev != self._device:
                        raise ValueError(f"frost_conv: {role} must reside on cuda:{self._device}")
                elif kind != 2 or ordinal != self._device:  # kDLCUDA == 2
                    raise ValueError(f"frost_conv: {role} must reside on cuda:{self._device}")
                ptrs.append(ptr)

        operands = variant_pack.operands(indices)
        for role, operand, shape, expected_stride, dtype in zip(self._roles, operands, self._shapes, self._strides, self._dtypes):
            actual_shape = tuple(operand.shape)
            actual_stride = tuple(operand.stride())
            if actual_shape != shape or actual_stride != expected_stride:
                raise ValueError(
                    f"frost_conv: {role} must have shape {shape} and compact channels-last stride {expected_stride}; "
                    f"got shape {actual_shape}, stride {actual_stride}"
                )
            if operand.dtype != dtype:
                raise ValueError(f"frost_conv: {role} must have dtype {dtype}; got {operand.dtype}")
            if native is None:
                ptr = int(operand.data_ptr())
                if not ptr:
                    raise ValueError(f"frost_conv: {role} must have a non-null device pointer")
                if ptr % 16:
                    raise ValueError(f"frost_conv: {role} must be 16-byte aligned")
                ptrs.append(ptr)

        # Output Y must be disjoint from X and W; with a residual C, Y may be
        # completely disjoint or alias C identically, never partially overlap.
        y_ptr, y_bytes = ptrs[2], self._nbytes[2]
        for idx in (0, 1):
            if _ranges_overlap(y_ptr, y_bytes, ptrs[idx], self._nbytes[idx]):
                raise ValueError(f"frost_conv: output Y must not overlap {self._roles[idx]}")
        if self._has_beta:
            c_ptr, c_bytes = ptrs[3], self._nbytes[3]
            if _ranges_overlap(y_ptr, y_bytes, c_ptr, c_bytes) and c_ptr != y_ptr:
                raise ValueError("frost_conv: output Y must not partially overlap residual C")

        flags = None
        if self._workspace_bytes:
            workspace = Workspace.over(variant_pack, self._workspace_bytes, "frost_conv")
            _check_dense_workspace_device(ctx.workspace, variant_pack.workspace, self._device)
            ws_start = variant_pack.workspace
            for role, op_ptr, op_bytes in zip(self._roles, ptrs, self._nbytes):
                if _ranges_overlap(ws_start, self._workspace_bytes, op_ptr, op_bytes):
                    raise ValueError(f"frost_conv: workspace must not overlap {role}")
            flags = workspace.view(0, "int32", (96,))

        alpha, beta = self._resolve_scalars(variant_pack, alpha_index=alpha_index, beta_index=beta_index)
        stream = _cuda.CUstream(require_stream(ctx.stream, "frost_conv"))
        return operands, flags, alpha, beta, stream

    def execute(self, graph, variant_pack, ctx: ExecutionContext) -> None:
        """Validate current storage and launch with zero-copy views and caller-owned scratch."""
        operands, flags, alpha, beta, stream = self._validate_execution(variant_pack, ctx)
        image, weight, output = operands[:3]
        c_input = operands[3].permute(0, 2, 3, 4, 1) if self._has_beta else None
        trailing = _trailing_launch_args(
            has_alpha=self._has_alpha,
            has_beta=self._has_beta,
            flags=flags,
            alpha=alpha,
            beta=beta,
            c_input=c_input,
        )
        # The graph follows PyTorch/cuDNN's NCDHW/KCTRS convention, while the
        # im2col template consumes zero-copy NDHWC/KTRSC/NZPQK views.
        self._compiled(
            image.permute(0, 2, 3, 4, 1),
            weight.permute(0, 2, 3, 4, 1),
            output.permute(0, 2, 3, 4, 1),
            stream,
            *self._conv_params,
            *trailing,
        )


class _Sm100FrostBlockScaleConvFpropPlan(CompiledPlan):
    """A graph-specialized NVFP4 convolution and its bound buffers. Corresponds to templates.sm100_block_scale_conv_fprop.py."""

    takes_variant_pack = True

    def __init__(self, compiled, analysis: FpropGraph, geometry, device: int):
        self._compiled = compiled
        block_scale = analysis.block_scale_data
        if block_scale is None:
            raise ValueError("frost_conv: block-scale plan requires block-scale graph metadata")
        output_quantize = analysis.output_quantize_data
        self._tensors = (analysis.image, analysis.weight, block_scale.sfa, block_scale.sfb, analysis.output)
        if output_quantize is not None:
            self._tensors += (output_quantize.scale,)
        self._indices = None
        self._device = int(device)

        image_shape = tuple(int(x) for x in analysis.image.dim)
        weight_shape = tuple(int(x) for x in analysis.weight.dim)
        output_shape = tuple(int(x) for x in analysis.output.dim)
        n, c, d, h, w = image_shape
        k, _c, t, r, s = weight_shape
        sf_c = _ceil_div(c, 16)
        sf_c_padded = _ceil_div(sf_c, 4) * 4
        sfb_k = _ceil_div(c * t * r * s, 16)
        sfb_bytes = 512 * _ceil_div(k, 128) * _ceil_div(sfb_k, 4)

        output_dtype_name, output_bits = _BLOCK_SCALE_OUTPUT_SPECS[analysis.output.data_type]
        physical_output_shape = _physical_channel_shape(output_shape, output_bits)
        output_dtypes = _runtime_dtype_names(output_dtype_name, output_bits)
        output_bytes = _logical_storage_bytes(output_shape, output_bits)

        self._expected = (
            (
                "A",
                _physical_channel_shape(image_shape, 4),
                _channels_last_3d_stride(_physical_channel_shape(image_shape, 4)),
                _FP4_RUNTIME_DTYPES,
                _logical_storage_bytes(image_shape, 4),
            ),
            (
                "B",
                _physical_channel_shape(weight_shape, 4),
                _channels_last_3d_stride(_physical_channel_shape(weight_shape, 4)),
                _FP4_RUNTIME_DTYPES,
                _logical_storage_bytes(weight_shape, 4),
            ),
            ("SFA", (n * d * h * w, sf_c_padded, 1), (sf_c_padded, 1, 1), frozenset(("float8_e4m3fn",)), n * d * h * w * sf_c_padded),
            ("SFB", (sfb_bytes,), (1,), frozenset(("float8_e4m3fn",)), sfb_bytes),
            (
                "D",
                physical_output_shape,
                _channels_last_3d_stride(physical_output_shape),
                output_dtypes,
                output_bytes,
            ),
        )
        if output_bits == 4:
            output_pixels = output_shape[0] * output_shape[2] * output_shape[3] * output_shape[4]
            output_scale_channels = output_shape[1] // 16
            self._expected += (
                (
                    "SFD",
                    (output_pixels, output_scale_channels, 1),
                    (output_scale_channels, 1, 1),
                    frozenset(("float8_e4m3fn",)),
                    output_pixels * output_scale_channels,
                ),
            )
        self._upper_padding, self._lower_padding, self._stride, self._dilation = geometry

    def execute(self, graph, variant_pack, ctx: ExecutionContext) -> None:
        launch_device = current_device()
        if launch_device != self._device:
            raise ValueError(f"frost_conv: plan was built for cuda:{self._device}, but execute would launch on cuda:{launch_device}")

        if self._indices is None:
            try:
                self._indices = [variant_pack.index_of(tensor.uid) for tensor in self._tensors]
            except KeyError as exc:
                raise ValueError(f"frost_conv: tensor uid {exc} is bound by the kernel but is not an operand of this graph") from exc

        operands = variant_pack.operands(self._indices)
        for i, (operand, (role, shape, stride, dtypes, required_bytes)) in enumerate(zip(operands, self._expected)):
            # Variant-pack normalization lends dense scale carriers the graph's
            # logical geometry. The kernel ABI still consumes physical scale
            # layouts, including F8_128x4 padding that is absent from that
            # geometry. Interpret the declared storage with a metadata-only
            # view, just as the backend interprets the same pointer.
            tensor = self._tensors[i]
            if (
                role in ("SFA", "SFB", "SFD")
                and tuple(operand.shape) == tuple(tensor.dim)
                and tuple(operand.stride()) == tuple(tensor.stride)
                and operand.dtype in dtypes
            ):
                operand = buffers.DeviceView(operand.data_ptr(), shape, operand.dtype, self._device)
                operands[i] = operand
            actual_shape = tuple(int(x) for x in operand.shape)
            actual_stride = tuple(int(x) for x in operand.stride())
            if actual_shape != shape or actual_stride != stride:
                raise ValueError(
                    f"frost_conv: {role} must have physical shape {shape} and stride {stride}; " f"got shape {actual_shape}, stride {actual_stride}"
                )
            if operand.dtype not in dtypes:
                expected_dtype = "native float4_e2m1fn_x2" if "float4_e2m1fn_x2" in dtypes else next(iter(dtypes))
                raise ValueError(f"frost_conv: {role} must have dtype {expected_dtype}; got {operand.dtype}")
            if int(operand.numel()) != _dense_span(actual_shape, actual_stride):
                raise ValueError(f"frost_conv: {role} must occupy one dense canonical span")
            actual_bytes = _operand_storage_bytes(operand)
            if actual_bytes != required_bytes:
                raise ValueError(f"frost_conv: {role} must contain exactly {required_bytes} bytes; got {actual_bytes}")
            if int(operand.data_ptr()) % 16:
                raise ValueError(f"frost_conv: {role} must be 16-byte aligned")

        image, weight, sfa, sfb, output, *output_scales = operands
        output_scale = output_scales[0] if output_scales else None
        self._compiled(
            image.permute(0, 2, 3, 4, 1),
            weight.permute(0, 2, 3, 4, 1),
            output.permute(0, 2, 3, 4, 1),
            sfa,
            sfb,
            cutlass.Float32(1.0),
            output_scale,
            cutlass.Float32(1.0),
            None,
            None,
            *(cutlass.Int32(value) for value in (*self._upper_padding, *self._lower_padding, *self._stride, *self._dilation)),
            _cuda.CUstream(require_stream(ctx.stream, "frost_conv")),
        )

    @staticmethod
    def _check_graph_support(analysis) -> None:
        node = analysis.conv_node
        block_scale = analysis.block_scale_data
        if block_scale is None:
            raise NotImplementedError("frost_conv: missing block-scale graph metadata")
        if analysis.alpha_scale is not None or analysis.beta_residual is not None:
            raise NotImplementedError("frost_conv: block-scale convolution does not support scaling or residual addition")
        image, weight, sfa, sfb, output = analysis.image, analysis.weight, block_scale.sfa, block_scale.sfb, analysis.output
        output_quantize = analysis.output_quantize_data
        output_scale = output_quantize.scale if output_quantize is not None else None
        conv_output = node.outputs["Y"]
        epilogue_output = analysis.epilogue_node.outputs["OUT_0"] if analysis.epilogue_node is not None else conv_output
        graph_tensors = (
            ("A", image),
            ("B", weight),
            ("SFA", sfa),
            ("SFB", sfb),
            ("dequantized A", block_scale.dequantized_image),
            ("dequantized B", block_scale.dequantized_weight),
            ("convolution result", conv_output),
            ("epilogue result", epilogue_output),
            ("D", output),
        ) + ((("SFD", output_scale),) if output_scale is not None else ())

        if analysis.epilogue_node is not None and analysis.epilogue_node.compute_data_type not in (None, cudnn.data_type.FLOAT):
            raise NotImplementedError("frost_conv: NVFP4 convolution requires FP32 pointwise compute")

        _check_5d_inputs(graph_tensors)
        _check_matching_channels(image, weight)
        c = int(image.dim[1])
        if c % 64 or (c > 256 and c % 256):
            raise NotImplementedError(f"frost_conv: unsupported NVFP4 input channels C={c}; C must be 64, 128, 192, 256, or a positive multiple of 256")
        cta_tile_k = min(c, 256)
        if (cta_tile_k == 256 and c % 256) or (cta_tile_k != 256 and c != cta_tile_k):
            raise NotImplementedError(f"frost_conv: illegal CTA-K={cta_tile_k} for C={c}")
        _check_fp32_compute_type(analysis.context)
        if image.data_type != cudnn.data_type.FP4_E2M1 or weight.data_type != cudnn.data_type.FP4_E2M1:
            raise NotImplementedError("frost_conv: block-scale A and B must use FP4_E2M1 storage")
        if sfa.data_type != cudnn.data_type.FP8_E4M3 or sfb.data_type != cudnn.data_type.FP8_E4M3:
            raise NotImplementedError("frost_conv: block-scale SFA and SFB must use FP8_E4M3 storage")
        if output_quantize is None:
            if output.data_type == cudnn.data_type.FP4_E2M1:
                raise NotImplementedError("frost_conv: FP4_E2M1 D requires a terminal block_scale_quantize and E4M3 SFD")
            if output.data_type not in _BLOCK_SCALE_OUTPUT_SPECS:
                supported = "FLOAT, HALF, BFLOAT16, FP8_E4M3, FP8_E5M2, or FP4_E2M1 with block_scale_quantize"
                raise NotImplementedError(f"frost_conv: unsupported block-scaled convolution output dtype {output.data_type}; expected {supported}")
        else:
            quantize = output_quantize.quantize_node
            quant_block_size = quantize.params.get("block_size")
            if quant_block_size not in (16, (16,), [16]):
                raise NotImplementedError(f"frost_conv: NVFP4 output quantization requires block_size=16; got {quant_block_size}")
            if quantize.params.get("axis") != 1:
                raise NotImplementedError("frost_conv: NVFP4 output quantization requires axis=1 (the output-channel axis)")
            if quantize.params.get("transpose") not in (None, False):
                raise NotImplementedError("frost_conv: NVFP4 output quantization does not support transpose=True")
            if output_quantize.group_offset is not None:
                raise NotImplementedError("frost_conv: NVFP4 output quantization does not support group_offset")
            if quantize.compute_data_type not in (None, cudnn.data_type.FLOAT):
                raise NotImplementedError("frost_conv: NVFP4 output quantization requires FP32 compute")
            if output_quantize.input.data_type != cudnn.data_type.FLOAT:
                raise NotImplementedError("frost_conv: NVFP4 output quantization requires a FLOAT convolution intermediate")
            if output.data_type != cudnn.data_type.FP4_E2M1 or output_scale.data_type != cudnn.data_type.FP8_E4M3:
                raise NotImplementedError("frost_conv: NVFP4 output requires FP4_E2M1 D and FP8_E4M3 SFD")
            if output.dim[1] % 64:
                raise NotImplementedError(f"frost_conv: NVFP4 output channels must be a multiple of 64; got {output.dim[1]}")

        expected_block_size = (1, 16, 1, 1, 1)
        for role, dequant in (("A", block_scale.image_dequant_node), ("B", block_scale.weight_dequant_node)):
            block_size = tuple(dequant.params.get("block_size") or ())
            if block_size != expected_block_size:
                raise NotImplementedError(f"frost_conv: {role} block_scale_dequantize requires block_size={expected_block_size}; got {block_size}")
            if dequant.params.get("is_negative_scale", False):
                raise NotImplementedError(f"frost_conv: {role} block_scale_dequantize does not support negative scale encoding")
            if dequant.compute_data_type not in (None, cudnn.data_type.FLOAT):
                raise NotImplementedError("frost_conv: block-scale dequantization requires FP32 compute")

        if node.compute_data_type not in (None, cudnn.data_type.FLOAT):
            raise NotImplementedError("frost_conv: NVFP4 convolution requires FP32 compute")
        if block_scale.dequantized_image.data_type != cudnn.data_type.FLOAT or block_scale.dequantized_weight.data_type != cudnn.data_type.FLOAT:
            raise NotImplementedError("frost_conv: block-scale dequantized A and B must be FP32 virtual intermediates")
        if tuple(block_scale.dequantized_image.dim) != tuple(image.dim) or tuple(block_scale.dequantized_weight.dim) != tuple(weight.dim):
            raise NotImplementedError("frost_conv: block-scale dequantized A and B must preserve their input dimensions")
        if analysis.epilogue_node is not None and conv_output.data_type != cudnn.data_type.FLOAT:
            raise NotImplementedError("frost_conv: an explicit unary epilogue requires a FLOAT convolution intermediate")

        _check_conv_mode(node)
        expected_output = _check_3d_conv_geometry(node, image, weight)
        _check_filter_offset_limit("frost_conv", weight, _tuple_param(node, "dilation", _ONE))
        _check_output_shapes(expected_output, (("convolution result", conv_output), ("epilogue result", epilogue_output), ("D", output)))

        output_dtype_name, output_bits = _BLOCK_SCALE_OUTPUT_SPECS[output.data_type]
        _check_alignment(
            image,
            weight,
            input_bits=4,
            output_bits=output_bits,
            input_dtype="float4_e2m1fn_x2",
            output_dtype=output_dtype_name,
        )

        expected_sfa = (image.dim[0], image.dim[1] // 16, *image.dim[2:])
        expected_sfb = (weight.dim[0], weight.dim[1] // 16, *weight.dim[2:])
        if tuple(sfa.dim) != expected_sfa or tuple(sfb.dim) != expected_sfb:
            raise NotImplementedError(
                f"frost_conv: scale shapes must be SFA={expected_sfa} and SFB={expected_sfb}; " f"got SFA={tuple(sfa.dim)}, SFB={tuple(sfb.dim)}"
            )

        if output_scale is not None:
            expected_sfd = (output.dim[0], output.dim[1] // 16, *output.dim[2:])
            if tuple(output_scale.dim) != expected_sfd:
                raise NotImplementedError(f"frost_conv: NVFP4 output scale shape must be SFD={expected_sfd}; got {tuple(output_scale.dim)}")

        layout_tensors = (
            ("A", image),
            ("B", weight),
            ("SFA", sfa),
            ("SFB", sfb),
            ("D", output),
        )
        if output_scale is not None:
            layout_tensors += (("SFD", output_scale),)
        _check_channels_last_3d_layout(layout_tensors, logical=True)
        if _reordering_name(sfa) is not None:
            raise NotImplementedError("frost_conv: SFA must use the unswizzled NONE layout")
        if _reordering_name(sfb) != "F8_128x4":
            raise NotImplementedError("frost_conv: SFB must declare F8_128x4 reordering")
        if output_scale is not None and _reordering_name(output_scale) is not None:
            raise NotImplementedError("frost_conv: SFD must use the unswizzled NONE layout")

    @classmethod
    def check_support(cls, analysis: FpropGraph) -> None:
        _check_cutedsl("frost_conv block-scale convolution", BLOCK_SCALE_CUTEDSL_MIN_VERSION)
        _check_sm100()
        cls._check_graph_support(analysis)


class FrostConvFpropEngine(BaseEngine):
    """Dispatch graph analysis to a plan-specific Frost convolution contract."""

    name = "frost_conv_fprop"
    behavior_notes = (behavior_note.RUNTIME_COMPILATION,)

    def check_support(self, graph: "pygraph") -> None:
        _check_no_shape_overrides(graph)
        analysis = analyze_fprop(graph)
        plan_type = _Sm100FrostBlockScaleConvFpropPlan if analysis.block_scale_data is not None else _Sm100FrostConvFpropPlan
        plan_type.check_support(analysis)

    def build_plan(self, graph: "pygraph", plan: PlanConfig, ctx: ExecutionContext = None) -> CompiledPlan:
        _check_no_shape_overrides(graph)
        analysis = analyze_fprop(graph)
        if analysis.block_scale_data is not None:
            _Sm100FrostBlockScaleConvFpropPlan.check_support(analysis)
            node = analysis.conv_node
            image, weight, output = analysis.image, analysis.weight, analysis.output
            ncdhw = tuple(image.dim)
            ktrs = (weight.dim[0], weight.dim[2], weight.dim[3], weight.dim[4])
            pre_padding = _tuple_param(node, "pre_padding", _ZERO)
            post_padding = _tuple_param(node, "post_padding", _ZERO)
            stride = _tuple_param(node, "stride", _ONE)
            dilation = _tuple_param(node, "dilation", _ONE)
            # Keep compiler-template imports lazy so engine discovery does not load them.
            from .templates.sm100_block_scale_conv_fprop import compile

            compiled = compile(
                ncdhw=ncdhw,
                ktrs=ktrs,
                upper_padding_dhw=post_padding,
                lower_padding_dhw=pre_padding,
                stride_dhw=stride,
                dilation_dhw=dilation,
                epilogue=analysis.epilogue,
                d_dtype=_cutlass_block_scale_output_dtype(output.data_type),
                epilogue_attrs=analysis.epilogue_attrs,
            )
            return _Sm100FrostBlockScaleConvFpropPlan(
                compiled,
                analysis,
                (post_padding, pre_padding, stride, dilation),
                current_device(),
            )
        else:
            _Sm100FrostConvFpropPlan.check_support(analysis)
            node = analysis.conv_node
            image, weight, output = analysis.image, analysis.weight, analysis.output
            alpha_scale = analysis.alpha_scale
            beta_residual = analysis.beta_residual
            has_alpha = alpha_scale is not None
            has_beta = beta_residual is not None
            ncdhw = tuple(image.dim)
            ktrs = (weight.dim[0], weight.dim[2], weight.dim[3], weight.dim[4])
            pre_padding = _tuple_param(node, "pre_padding", _ZERO)
            post_padding = _tuple_param(node, "post_padding", _ZERO)
            stride = _tuple_param(node, "stride", _ONE)
            dilation = _tuple_param(node, "dilation", _ONE)
            # Keep compiler-template imports lazy so engine discovery does not load them.
            from .templates.sm100_conv_fprop import compile

            ab_dtype = _CUTLASS_STORAGE_DTYPES[_storage_dtype_name(_effective_dtype(image, analysis.context))]
            c_dtype = _CUTLASS_STORAGE_DTYPES[_storage_dtype_name(_effective_dtype(output, analysis.context))]
            compiled = compile(
                ncdhw=ncdhw,
                ktrs=ktrs,
                upper_padding_dhw=post_padding,
                lower_padding_dhw=pre_padding,
                stride_dhw=stride,
                dilation_dhw=dilation,
                epilogue=analysis.epilogue,
                epilogue_attrs=analysis.epilogue_attrs,
                ab_dtype=ab_dtype,
                c_dtype=c_dtype,
                has_alpha=has_alpha,
                has_beta=has_beta,
            )
            return _Sm100FrostConvFpropPlan(
                compiled,
                (image, weight, output),
                current_device(),
                (post_padding, pre_padding, stride, dilation),
                alpha_scale=alpha_scale,
                beta_residual=beta_residual,
                context=analysis.context,
            )


def FrostConvFpropEngines(ids: dict[str, int]) -> list[BaseEngine]:
    """The forward-convolution engines the manifest asked for, with assigned ids."""
    from .depthwise_engine import ConvDepthwiseEngine
    from .small_dense_engine import ConvSmallDenseEngine
    from .low_channel_engine import ConvLowChannelEngine

    out = []
    for cls in (FrostConvFpropEngine, ConvDepthwiseEngine, ConvSmallDenseEngine, ConvLowChannelEngine):
        if cls.name in ids:
            engine = cls()
            engine.engine_id = ids[cls.name]
            out.append(engine)
    return out
