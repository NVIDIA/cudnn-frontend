# SPDX-License-Identifier: Apache-2.0

"""Ordinary and workspace split-K stores bind matching tap element types."""

import importlib

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


@pytest.mark.parametrize("family", ["sm100", "sm120"])
@pytest.mark.parametrize("dtype", ["uint8", "int8", "fp32"])
def test_ordinary_and_splitk_taps_share_store_pointer_type(family, dtype):
    from cudnn.gemm.frost.compiler import _splitk_epilogue_bindings
    from cudnn.gemm.frost.fusion_ir import FusionChain, MatmulSpec, OutputSpec

    codegen = importlib.import_module(f"cudnn.gemm.frost.{family}.epilogue_codegen")
    chain = FusionChain(
        matmul=MatmulSpec(M=128, N=128, K=4096),
        output_specs=[OutputSpec(source_ref=-1, dtype="fp32"), OutputSpec(source_ref=-1, dtype=dtype)],
    )
    snippets = codegen.generate(chain, vec_bytes_epi=16, output_elem_bytes=4, tma_slots=frozenset(), packed_lanes=False)
    reducer = _splitk_epilogue_bindings(chain, len(snippets.tap_kernel_params))
    assert "gC_tap_0_ptr = mC_tap_0.iterator.raw_ptr()" in snippets.tap_ptr_binds
    assert "gC_tap_0_ptr = taps[0].iterator.raw_ptr()" in reducer
    if dtype == "uint8":
        assert "gC_tap_1_ptr = cute.recast_ptr(mC_tap_1.iterator, dtype=cutlass.Int8).raw_ptr()" in snippets.tap_ptr_binds
        assert "gC_tap_1_ptr = cute.recast_ptr(taps[1].iterator, dtype=cutlass.Int8).raw_ptr()" in reducer
        assert ".to(cutlass.Uint8).bitcast(cutlass.Int8)" in snippets.epilogue
    else:
        assert "gC_tap_1_ptr = mC_tap_1.iterator.raw_ptr()" in snippets.tap_ptr_binds
        assert "gC_tap_1_ptr = taps[1].iterator.raw_ptr()" in reducer
        assert "cute.recast_ptr" not in reducer
