# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Quantize BF16 rows for batch-invariant MegaMoE without staging routing metadata."""

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32

from ...quant_def import QuantKind
from .mxfp4_spec import input_block_amax, input_quantize_block_precast as mxfp4_input_block
from .mxfp8_device import ScalarF32
from .mxfp8_spec import input_quantize_amax_precast as mxfp8_input_block
from .nvfp4_spec import input_quantize_block_precast as nvfp4_input_block


_AOT_SYMBOL = "megamoe_bf16_input_quantization"


class BatchInvariantInputQuantization:
    """Encode contiguous [tokens, hidden] BF16 inputs into the token communication layout.

    The output uses QuantKind.activation_dtype. FP4 packs two elements per byte.
    Scale rows are zero-padded to a 16-byte boundary.
    Pass the offline FP32 normalization multiplier
    for NVFP4 and None for the MX formats. The token count is dynamic.
    """

    def __init__(self, quant_kind: str, hidden_size: int):
        kind = QuantKind(quant_kind)
        if type(hidden_size) is not int or hidden_size <= 0 or hidden_size % 32:
            raise ValueError("Input quantization requires hidden_size to be a positive multiple of 32.")
        self.quant_kind = kind.value
        self.hidden_size = hidden_size
        self.activation_dtype = kind.activation_dtype
        self.activation_sf_dtype = kind.sf_dtype
        self.sf_vec_size = kind.sf_vec_size
        self.num_scales = hidden_size // self.sf_vec_size
        self.activation_sf_hidden_padded = (self.num_scales + 15) // 16 * 16
        self.threads = min(128, (self.num_scales + 31) // 32 * 32)

    def name(self) -> str:
        return f"{_AOT_SYMBOL}_{self.quant_kind}_h{self.hidden_size}_sf{self.activation_sf_hidden_padded}"

    def aot_compile(self, out_path: Optional[str] = None):
        """Compile for any number of live tokens or serialize to a TVM FFI object."""
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
        from cutlass.cute.typing import sym_int64

        tokens = sym_int64(divisibility=1)

        def fake(dtype, cols):
            return make_fake_compact_tensor(dtype, (tokens, cols), stride_order=(1, 0), assumed_align=16)

        compiled = cute.compile[cute.EnableTVMFFI(True)](
            self,
            fake(cutlass.BFloat16, self.hidden_size),
            fake(self.activation_dtype, self.hidden_size),
            fake(self.activation_sf_dtype, self.activation_sf_hidden_padded),
            make_fake_stream(),
            Float32(1.0) if self.quant_kind == "nvfp4" else None,
        )
        if out_path is None:
            return compiled
        compiled.export_to_c(out_path, function_name=_AOT_SYMBOL, export_only_tvm_ffi_symbols=True)
        return out_path

    @staticmethod
    def load_compiled(path: str):
        from cutlass.cute.runtime import load_module

        return load_module(path, enable_tvm_ffi=True)[_AOT_SYMBOL]

    @cute.jit
    def __call__(
        self,
        activation_bf16: cute.Tensor,
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        stream: cuda.CUstream,
        norm_const: Optional[Float32] = None,
    ):
        if cutlass.const_expr((norm_const is not None) != (self.quant_kind == "nvfp4")):
            raise ValueError("norm_const must be supplied for NVFP4 only.")
        if activation_bf16.shape[0] > 0:
            self._kernel(activation_bf16, activation, activation_sf, norm_const).launch(
                grid=(activation_bf16.shape[0], 1, 1), block=(self.threads, 1, 1), stream=stream
            )

    @cute.kernel
    def _kernel(self, source: cute.Tensor, data: cute.Tensor, scales: cute.Tensor, norm_const: Optional[Float32]):
        # Use a 64-bit row offset even when the token index itself fits in Int32.
        token = cutlass.Int64(cute.arch.block_idx()[0])
        tid = cute.arch.thread_idx()[0]
        width = self.sf_vec_size
        src = cute.zipped_divide(source[token, None], (width,))
        dst = cute.zipped_divide(data[token, None], (width,))
        load = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
        store = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.activation_dtype,
            num_bits_per_copy=min(128, width * self.activation_dtype.width),
        )
        for group in cutlass.range(tid, self.num_scales, self.threads):
            block = cute.make_rmem_tensor((width,), cutlass.BFloat16)
            cute.copy(load, src[(None,), (group,)], block)
            registers = cute.make_rmem_tensor((width,), Float32)
            registers.store(block.load().to(Float32))
            values = tuple(registers[i] for i in range(width))
            if cutlass.const_expr(self.quant_kind == "nvfp4"):
                scaled, scale = nvfp4_input_block(ScalarF32, values, norm=norm_const)
            elif cutlass.const_expr(self.quant_kind in ("mxfp4", "mxfp4_mxfp8")):
                scaled, scale = mxfp4_input_block(ScalarF32, values, self.quant_kind)
            else:
                # Both FP8 encodings use the mixed path's ordered low/high 16-element maxima.
                maximum = input_block_amax(ScalarF32, values, "mxfp4_mxfp8")
                scaled, scale = mxfp8_input_block(ScalarF32, values, maximum, self.quant_kind)
            for i in cutlass.range_constexpr(width):
                registers[i] = scaled[i]
            codes = cute.make_rmem_tensor((width,), self.activation_dtype)
            codes.store(registers.load().to(self.activation_dtype))
            cute.copy(store, codes, dst[(None,), (group,)])
            scales[token, group] = scale
        if cutlass.const_expr(self.num_scales != self.activation_sf_hidden_padded):
            if tid < self.activation_sf_hidden_padded - self.num_scales:
                scales[token, self.num_scales + tid] = cutlass.Uint8(0).bitcast(self.activation_sf_dtype)
