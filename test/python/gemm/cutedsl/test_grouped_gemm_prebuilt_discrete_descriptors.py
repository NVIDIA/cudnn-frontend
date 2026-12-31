# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prebuilt per-expert TMA descriptors (descriptors_only / descriptors_prebuilt) for SM100/SM103 grouped GEMM kernels.

Covers all eight low-level kernel classes:
- BlockScaledMoEGroupedGemmGluBiasKernel (MXFP8 GLU, interleaved_32 & gate_then_up)
- MoEGroupedGemmGluBiasBf16Kernel (BF16 GLU, interleaved_32 & gate_then_up)
- BlockScaledMoEGroupedGemmDgluDbiasKernel (MXFP8 dGLU, interleaved_32 & gate_then_up)
- MoEGroupedGemmDgluDbiasBf16Kernel (BF16 dGLU, interleaved_32 & gate_then_up)
- BlockScaledMoEGroupedGemmQuantKernel (MXFP8 Quant, N_CHUNK caller_reset)
- MoEGroupedGemmBf16Kernel (BF16 Unfused, streaming_signal + N_CHUNK caller_reset)
- BlockScaledMoEGroupedGemmWgradKernel (MXFP8 Wgrad, discrete & dense, trigger_then_wait_at_exit)
- MoEGroupedGemmWgradBF16Kernel (BF16 Wgrad, discrete, trigger_then_wait_at_exit)

Also verifies workspace reuse and CUDA Graph replay with in-place descriptor overwrites.
"""

import pytest
import torch

from determinism_utils import assert_bitwise


def _assert_tensor_bitwise(actual: torch.Tensor, expected: torch.Tensor, label: str):
    assert_bitwise({"out": actual}, {"out": expected}, label)


def _skip_unless_sm100_or_sm103():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_state, cutedsl_too_old
    from cudnn.tensor_adapter import has_tcgen05

    cc = torch.cuda.get_device_capability()
    if cc not in ((10, 0), (10, 3)) or not has_tcgen05(cc[0]):
        pytest.skip("Prebuilt discrete descriptor kernels target SM100/SM103")
    if cutedsl_too_old(cutedsl_state()[1]):
        pytest.skip(f"CuTe DSL is older than the library floor: {cutedsl_state()[1]}")
    reason = cutedsl_arch_requirement_error(cc)
    if reason is not None:
        pytest.skip(reason)


def _as_mkl(x: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    return x.as_strided((m, k, 1), (k, 1, m * k))


def _ptr_array(tensors):
    return torch.tensor([t.data_ptr() for t in tensors], device="cuda", dtype=torch.int64)


def _make_mxfp8_tensor(rows: int, cols: int, generator: torch.Generator):
    """Create an E4M3 tensor and matching block-scaled E8M0 scale atoms (sf_vec_size=32)."""
    raw = torch.randn(rows, cols, generator=generator, device="cuda", dtype=torch.float32) * 0.5
    data = raw.to(torch.float8_e4m3fn)
    # Block-scaled SF atom covers 128 rows x 4 scale-blocks (128 cols for sf_vec_size=32) = 512 bytes.
    sf_rows = ((rows + 127) // 128) * 128
    sf_k_blocks = (((cols // 32) + 3) // 4) * 4
    sf_elems = sf_rows * sf_k_blocks
    # Exponent 127 = 2^0 = 1.0 (plus small bounded variation in [125..129]).
    sf_u8 = torch.randint(125, 130, (sf_elems,), generator=generator, device="cuda", dtype=torch.uint8)
    sf = sf_u8.view(torch.float8_e8m0fnu)
    return data, sf


# ---------------------------------------------------------------------------
# CPU-only constructor option validation across all 8 kernels
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_prebuilt_descriptor_option_validation():
    import cutlass
    from cudnn.gemm.cutedsl.grouped.dglu.moe_blockscaled_grouped_gemm_dglu_dbias import (
        BlockScaledMoEGroupedGemmDgluDbiasKernel,
    )
    from cudnn.gemm.cutedsl.grouped.dglu.moe_grouped_gemm_dglu_dbias import MoEGroupedGemmDgluDbiasBf16Kernel
    from cudnn.gemm.cutedsl.grouped.glu.moe_blockscaled_grouped_gemm_glu_bias import (
        BlockScaledMoEGroupedGemmGluBiasKernel,
    )
    from cudnn.gemm.cutedsl.grouped.glu.moe_grouped_gemm_glu_bias import MoEGroupedGemmGluBiasBf16Kernel
    from cudnn.gemm.cutedsl.grouped.moe_streaming_output_chunk_tile_scheduler import (
        StreamingOutputNotifyConfig,
        StreamingOutputNotifyMode,
    )
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode, WGradInputOrder
    from cudnn.gemm.cutedsl.grouped.quant.grouped_gemm_quant import BlockScaledMoEGroupedGemmQuantKernel
    from cudnn.gemm.cutedsl.grouped.unfused.moe_grouped_gemm import MoEGroupedGemmBf16Kernel
    from cudnn.gemm.cutedsl.grouped.wgrad.moe_blockscaled_grouped_gemm_wgrad import (
        BlockScaledMoEGroupedGemmWgradKernel,
    )
    from cudnn.gemm.cutedsl.grouped.wgrad.moe_grouped_gemm_wgrad import MoEGroupedGemmWgradBF16Kernel

    common_2cta = dict(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        expert_cnt=4,
    )

    # 1. Mutual exclusion and descriptors_only + use_pdl rejection on every kernel.
    builders = [
        lambda **kw: BlockScaledMoEGroupedGemmGluBiasKernel(
            sf_vec_size=32,
            vectorized_f32=True,
            generate_sfd=False,
            discrete_col_sfd=False,
            enable_bias=False,
            weight_mode=MoEWeightMode.DISCRETE,
            **common_2cta,
            **kw,
        ),
        lambda **kw: MoEGroupedGemmGluBiasBf16Kernel(
            vectorized_f32=True,
            weight_mode=MoEWeightMode.DISCRETE,
            **common_2cta,
            **kw,
        ),
        lambda **kw: BlockScaledMoEGroupedGemmDgluDbiasKernel(
            sf_vec_size=32,
            vectorized_f32=True,
            discrete_col_sfd=False,
            weight_mode=MoEWeightMode.DISCRETE,
            **common_2cta,
            **kw,
        ),
        lambda **kw: MoEGroupedGemmDgluDbiasBf16Kernel(
            vectorized_f32=True,
            weight_mode=MoEWeightMode.DISCRETE,
            **common_2cta,
            **kw,
        ),
        lambda **kw: BlockScaledMoEGroupedGemmQuantKernel(
            sf_vec_size=32,
            vectorized_f32=True,
            generate_sfd=False,
            discrete_col_sfd=False,
            enable_bias=False,
            weight_mode=MoEWeightMode.DISCRETE,
            **common_2cta,
            **kw,
        ),
        lambda **kw: MoEGroupedGemmBf16Kernel(
            vectorized_f32=True,
            generate_c=False,
            enable_bias=False,
            weight_mode=MoEWeightMode.DISCRETE,
            **common_2cta,
            **kw,
        ),
        lambda **kw: BlockScaledMoEGroupedGemmWgradKernel(
            sf_vec_size=32,
            weight_mode=MoEWeightMode.DISCRETE,
            input_order=WGradInputOrder.Tensor2D,
            **common_2cta,
            **kw,
        ),
        lambda **kw: MoEGroupedGemmWgradBF16Kernel(
            weight_mode=MoEWeightMode.DISCRETE,
            input_order=WGradInputOrder.Tensor2D,
            **common_2cta,
            **kw,
        ),
    ]
    for build in builders:
        with pytest.raises(ValueError, match="mutually exclusive"):
            build(descriptors_only=True, descriptors_prebuilt=True)
        with pytest.raises(ValueError, match="without PDL"):
            build(descriptors_only=True, use_pdl=True)

    # 2. DENSE rejects descriptors_only/descriptors_prebuilt on the 6 non-wgrad kernels and BF16 Tensor2D wgrad.
    for cls, extra in [
        (BlockScaledMoEGroupedGemmGluBiasKernel, dict(sf_vec_size=32, vectorized_f32=True, generate_sfd=False, discrete_col_sfd=False, enable_bias=False)),
        (MoEGroupedGemmGluBiasBf16Kernel, dict(vectorized_f32=True)),
        (BlockScaledMoEGroupedGemmDgluDbiasKernel, dict(sf_vec_size=32, vectorized_f32=True, discrete_col_sfd=False)),
        (MoEGroupedGemmDgluDbiasBf16Kernel, dict(vectorized_f32=True)),
        (BlockScaledMoEGroupedGemmQuantKernel, dict(sf_vec_size=32, vectorized_f32=True, generate_sfd=False, discrete_col_sfd=False, enable_bias=False)),
        (MoEGroupedGemmBf16Kernel, dict(vectorized_f32=True, generate_c=False, enable_bias=False)),
        (MoEGroupedGemmWgradBF16Kernel, dict(input_order=WGradInputOrder.Tensor2D)),
    ]:
        with pytest.raises(ValueError, match="DISCRETE"):
            cls(weight_mode=MoEWeightMode.DENSE, descriptors_only=True, **common_2cta, **extra)
        with pytest.raises(ValueError, match="DISCRETE"):
            cls(weight_mode=MoEWeightMode.DENSE, descriptors_prebuilt=True, **common_2cta, **extra)

    # Global-descriptor wgrad subclasses have no descriptor helper and must reject both flags.
    from cudnn.gemm.cutedsl.grouped.wgrad.moe_blockscaled_grouped_gemm_wgrad_dense import (
        BlockScaledMoEGroupedGemmWgradDenseKernel,
    )

    for flag in ("descriptors_only", "descriptors_prebuilt"):
        with pytest.raises(ValueError, match="descriptor helper"):
            BlockScaledMoEGroupedGemmWgradDenseKernel(
                sf_vec_size=32,
                weight_mode=MoEWeightMode.DENSE,
                input_order=WGradInputOrder.Tensor2D,
                **{flag: True},
                **common_2cta,
            )

    # Stock block-scaled wgrad builds per-expert SFA/SFB descriptors even for DENSE weights, so both flags are allowed.
    k_wg_dense = BlockScaledMoEGroupedGemmWgradKernel(
        sf_vec_size=32,
        weight_mode=MoEWeightMode.DENSE,
        input_order=WGradInputOrder.Tensor2D,
        atomic_counter_claim=True,
        use_pdl=True,
        pdl_mode="trigger_then_wait_at_exit",
        descriptors_prebuilt=True,
        **common_2cta,
    )
    assert k_wg_dense.descriptors_prebuilt

    # 3. DISCRETE without descriptors_prebuilt still rejects use_pdl=True and streaming_signal_capacity.
    with pytest.raises(ValueError):
        BlockScaledMoEGroupedGemmGluBiasKernel(
            sf_vec_size=32,
            vectorized_f32=True,
            generate_sfd=False,
            discrete_col_sfd=False,
            enable_bias=False,
            weight_mode=MoEWeightMode.DISCRETE,
            use_dynamic_sched=True,
            streaming_signal_capacity=8,
            **common_2cta,
        )
    with pytest.raises(ValueError):
        MoEGroupedGemmGluBiasBf16Kernel(
            vectorized_f32=True,
            weight_mode=MoEWeightMode.DISCRETE,
            use_dynamic_sched=True,
            streaming_signal_capacity=8,
            **common_2cta,
        )
    with pytest.raises(ValueError):
        BlockScaledMoEGroupedGemmWgradKernel(
            sf_vec_size=32,
            weight_mode=MoEWeightMode.DISCRETE,
            input_order=WGradInputOrder.Tensor2D,
            use_pdl=True,
            pdl_mode="trigger_then_wait_at_exit",
            **common_2cta,
        )
    with pytest.raises(ValueError):
        MoEGroupedGemmWgradBF16Kernel(
            weight_mode=MoEWeightMode.DISCRETE,
            input_order=WGradInputOrder.Tensor2D,
            use_pdl=True,
            pdl_mode="trigger_then_wait_at_exit",
            **common_2cta,
        )

    # 4. Valid prebuilt combinations construct cleanly with matching workspace sizes.
    notify = StreamingOutputNotifyConfig(StreamingOutputNotifyMode.N_CHUNK, 256, 2, caller_reset=True, clusters_beside_consumer=1)
    for cls, extra in [
        (BlockScaledMoEGroupedGemmQuantKernel, dict(sf_vec_size=32, vectorized_f32=True, generate_sfd=False, discrete_col_sfd=False, enable_bias=False)),
        (MoEGroupedGemmBf16Kernel, dict(vectorized_f32=True, generate_c=False, enable_bias=False)),
    ]:
        k_desc = cls(
            weight_mode=MoEWeightMode.DISCRETE,
            use_dynamic_sched=True,
            streaming_output_notify=notify,
            descriptors_only=True,
            **common_2cta,
            **extra,
        )
        k_main = cls(
            weight_mode=MoEWeightMode.DISCRETE,
            use_dynamic_sched=True,
            streaming_output_notify=notify,
            use_pdl=True,
            descriptors_prebuilt=True,
            **common_2cta,
            **extra,
        )
        assert k_desc.get_workspace_bytes() == k_main.get_workspace_bytes()

    for cls, extra in [
        (BlockScaledMoEGroupedGemmGluBiasKernel, dict(sf_vec_size=32, vectorized_f32=True, generate_sfd=False, discrete_col_sfd=False, enable_bias=False)),
        (MoEGroupedGemmGluBiasBf16Kernel, dict(vectorized_f32=True)),
        (BlockScaledMoEGroupedGemmDgluDbiasKernel, dict(sf_vec_size=32, vectorized_f32=True, discrete_col_sfd=False)),
        (MoEGroupedGemmDgluDbiasBf16Kernel, dict(vectorized_f32=True)),
    ]:
        k_desc = cls(
            weight_mode=MoEWeightMode.DISCRETE,
            use_dynamic_sched=True,
            streaming_signal_capacity=8,
            descriptors_only=True,
            **common_2cta,
            **extra,
        )
        k_main = cls(
            weight_mode=MoEWeightMode.DISCRETE,
            use_dynamic_sched=True,
            streaming_signal_capacity=8,
            use_pdl=True,
            descriptors_prebuilt=True,
            **common_2cta,
            **extra,
        )
        assert k_desc.get_workspace_bytes() == k_main.get_workspace_bytes()


# ---------------------------------------------------------------------------
# GPU tests: two-stage prebuilt descriptors vs standard discrete execution
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("glu_layout", ["interleaved_32", "gate_then_up"])
def test_bf16_glu_prebuilt_discrete_descriptors(glu_layout):
    _skip_unless_sm100_or_sm103()
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.runtime import from_dlpack
    from cutlass.utils import HardwareInfo
    from cudnn.gemm.cutedsl.grouped.glu.moe_grouped_gemm_glu_bias import MoEGroupedGemmGluBiasBf16Kernel
    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import reset_streaming_signal_workspace
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    experts, n, k = 4, 512, 512
    blocks = [256, 0, 512, 256]
    rows = sum(blocks)
    cap = rows // 256
    g = torch.Generator(device="cuda").manual_seed(11)
    a = torch.randn(rows, k, generator=g, device="cuda", dtype=torch.bfloat16) * 0.25
    b_list = [torch.randn(n, k, generator=g, device="cuda", dtype=torch.bfloat16) * 0.25 for _ in range(experts)]
    b_ptrs = _ptr_array(b_list)
    offsets = torch.tensor(blocks, device="cuda", dtype=torch.int32).cumsum(0).to(torch.int32)
    alpha = torch.rand(experts, generator=g, device="cuda") + 0.5
    prob = torch.rand(rows, 1, 1, generator=g, device="cuda")
    clusters = HardwareInfo().get_max_active_clusters(2)
    cu_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    common = dict(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vectorized_f32=True,
        expert_cnt=experts,
        weight_mode=MoEWeightMode.DISCRETE,
        use_dynamic_sched=True,
        generate_c=True,
        glu_layout=glu_layout,
    )
    k_ref = MoEGroupedGemmGluBiasBf16Kernel(**common)
    k_desc = MoEGroupedGemmGluBiasBf16Kernel(**common, streaming_signal_capacity=cap, descriptors_only=True)
    k_main = MoEGroupedGemmGluBiasBf16Kernel(**common, streaming_signal_capacity=cap, descriptors_prebuilt=True)
    assert k_desc.get_workspace_bytes() == k_main.get_workspace_bytes()

    def run_k(kernel, ws):
        c = torch.full((rows, n), float("nan"), device="cuda", dtype=torch.bfloat16)
        d = torch.full((rows, n // 2), float("nan"), device="cuda", dtype=torch.bfloat16)
        compiled = cute.compile(
            kernel,
            from_dlpack(_as_mkl(a), assumed_align=16),
            from_dlpack(b_ptrs, assumed_align=16).iterator,
            cutlass.Int32(n),
            cutlass.Int32(k),
            cutlass.Int64(k),
            OperandMajorMode.K,
            from_dlpack(ws, assumed_align=128).iterator,
            from_dlpack(_as_mkl(c), assumed_align=16),
            from_dlpack(_as_mkl(d), assumed_align=16),
            from_dlpack(offsets, assumed_align=4),
            from_dlpack(alpha, assumed_align=16),
            from_dlpack(prob, assumed_align=16),
            None,
            clusters,
            cu_stream,
        )
        compiled(
            from_dlpack(_as_mkl(a), assumed_align=16),
            from_dlpack(b_ptrs, assumed_align=16).iterator,
            cutlass.Int32(n),
            cutlass.Int32(k),
            cutlass.Int64(k),
            from_dlpack(ws, assumed_align=128).iterator,
            from_dlpack(_as_mkl(c), assumed_align=16),
            from_dlpack(_as_mkl(d), assumed_align=16),
            from_dlpack(offsets, assumed_align=4),
            from_dlpack(alpha, assumed_align=16),
            from_dlpack(prob, assumed_align=16),
            None,
            cu_stream,
        )
        return c, d

    ws_ref = torch.zeros(k_ref.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    c_ref, d_ref = run_k(k_ref, ws_ref)

    ws = torch.zeros(k_main.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    reset_streaming_signal_workspace(ws, k_main, all_complete=True)
    run_k(k_desc, ws)
    c_out, d_out = run_k(k_main, ws)
    torch.cuda.synchronize()
    _assert_tensor_bitwise(c_out, c_ref, f"bf16 glu {glu_layout} C")
    _assert_tensor_bitwise(d_out, d_ref, f"bf16 glu {glu_layout} D")


@pytest.mark.L0
@pytest.mark.parametrize("glu_layout", ["interleaved_32", "gate_then_up"])
def test_mxfp8_glu_prebuilt_discrete_descriptors(glu_layout):
    _skip_unless_sm100_or_sm103()
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.runtime import from_dlpack
    from cutlass.utils import HardwareInfo
    from cudnn.gemm.cutedsl.grouped.glu.moe_blockscaled_grouped_gemm_glu_bias import (
        BlockScaledMoEGroupedGemmGluBiasKernel,
    )
    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import reset_streaming_signal_workspace
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    experts, n, k = 4, 512, 512
    blocks = [256, 0, 512, 256]
    rows = sum(blocks)
    cap = rows // 256
    g = torch.Generator(device="cuda").manual_seed(13)
    a, sfa = _make_mxfp8_tensor(rows, k, g)
    b_pairs = [_make_mxfp8_tensor(n, k, g) for _ in range(experts)]
    b_list = [p[0] for p in b_pairs]
    sfb_list = [p[1] for p in b_pairs]
    b_ptrs = _ptr_array(b_list)
    sfb_ptrs = _ptr_array(sfb_list)
    offsets = torch.tensor(blocks, device="cuda", dtype=torch.int32).cumsum(0).to(torch.int32)
    alpha = torch.rand(experts, generator=g, device="cuda") + 0.5
    prob = torch.rand(rows, 1, 1, generator=g, device="cuda")
    clusters = HardwareInfo().get_max_active_clusters(2)
    cu_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    common = dict(
        sf_vec_size=32,
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vectorized_f32=True,
        generate_sfd=False,
        discrete_col_sfd=False,
        enable_bias=False,
        expert_cnt=experts,
        weight_mode=MoEWeightMode.DISCRETE,
        use_dynamic_sched=True,
        glu_layout=glu_layout,
    )
    k_ref = BlockScaledMoEGroupedGemmGluBiasKernel(**common)
    k_desc = BlockScaledMoEGroupedGemmGluBiasKernel(**common, streaming_signal_capacity=cap, descriptors_only=True)
    k_main = BlockScaledMoEGroupedGemmGluBiasKernel(**common, streaming_signal_capacity=cap, descriptors_prebuilt=True)
    assert k_desc.get_workspace_bytes() == k_main.get_workspace_bytes()

    def run_k(kernel, ws):
        c = torch.full((rows, n), float("nan"), device="cuda", dtype=torch.bfloat16)
        d = torch.full((rows, n // 2), float("nan"), device="cuda", dtype=torch.bfloat16)
        args = (
            from_dlpack(_as_mkl(a), assumed_align=16),
            from_dlpack(b_ptrs, assumed_align=16).iterator,
            from_dlpack(sfb_ptrs, assumed_align=16).iterator,
            cutlass.Int32(n),
            cutlass.Int32(k),
            cutlass.Int64(k),
            OperandMajorMode.K,
            from_dlpack(ws, assumed_align=128).iterator,
            from_dlpack(_as_mkl(c), assumed_align=16),
            from_dlpack(_as_mkl(d), assumed_align=16),
            None,
            from_dlpack(sfa, assumed_align=16),
            None,
            None,
            None,
            None,
            from_dlpack(offsets, assumed_align=4),
            from_dlpack(alpha, assumed_align=16),
            from_dlpack(prob, assumed_align=16),
            None,
            clusters,
            cu_stream,
        )
        compiled = cute.compile(kernel, *args)
        launch = [x for i, x in enumerate(args) if i not in (6, 20)]
        compiled(*launch)
        return c, d

    ws_ref = torch.zeros(k_ref.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    c_ref, d_ref = run_k(k_ref, ws_ref)

    ws = torch.zeros(k_main.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    reset_streaming_signal_workspace(ws, k_main, all_complete=True)
    run_k(k_desc, ws)
    c_out, d_out = run_k(k_main, ws)
    torch.cuda.synchronize()
    _assert_tensor_bitwise(c_out, c_ref, f"mxfp8 glu {glu_layout} C")
    _assert_tensor_bitwise(d_out, d_ref, f"mxfp8 glu {glu_layout} D")


@pytest.mark.L0
@pytest.mark.parametrize("glu_layout", ["interleaved_32", "gate_then_up"])
def test_bf16_dglu_prebuilt_discrete_descriptors(glu_layout):
    _skip_unless_sm100_or_sm103()
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.runtime import from_dlpack
    from cutlass.utils import HardwareInfo
    from cudnn.gemm.cutedsl.grouped.dglu.moe_grouped_gemm_dglu_dbias import MoEGroupedGemmDgluDbiasBf16Kernel
    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import reset_streaming_signal_workspace
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    experts, n_half, k = 4, 256, 512
    blocks = [256, 0, 512, 256]
    rows = sum(blocks)
    cap = rows // 256
    g = torch.Generator(device="cuda").manual_seed(17)
    a = torch.randn(rows, k, generator=g, device="cuda", dtype=torch.bfloat16) * 0.25
    b_list = [torch.randn(n_half, k, generator=g, device="cuda", dtype=torch.bfloat16) * 0.25 for _ in range(experts)]
    b_ptrs = _ptr_array(b_list)
    c_in = torch.randn(rows, 2 * n_half, generator=g, device="cuda", dtype=torch.bfloat16) * 0.25
    offsets = torch.tensor(blocks, device="cuda", dtype=torch.int32).cumsum(0).to(torch.int32)
    alpha = torch.ones(experts, device="cuda", dtype=torch.float32)
    beta = torch.ones(experts, device="cuda", dtype=torch.float32)
    prob = torch.rand(rows, 1, 1, generator=g, device="cuda")
    clusters = HardwareInfo().get_max_active_clusters(2)
    cu_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    common = dict(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vectorized_f32=True,
        expert_cnt=experts,
        weight_mode=MoEWeightMode.DISCRETE,
        use_dynamic_sched=True,
        act_func="dswiglu",
        glu_layout=glu_layout,
        deterministic=True,
    )
    k_ref = MoEGroupedGemmDgluDbiasBf16Kernel(**common)
    k_desc = MoEGroupedGemmDgluDbiasBf16Kernel(**common, streaming_signal_capacity=cap, descriptors_only=True)
    k_main = MoEGroupedGemmDgluDbiasBf16Kernel(**common, streaming_signal_capacity=cap, descriptors_prebuilt=True)
    assert k_desc.get_workspace_bytes() == k_main.get_workspace_bytes()

    def run_k(kernel, ws):
        d = torch.full((rows, 2 * n_half), float("nan"), device="cuda", dtype=torch.bfloat16)
        dprob = torch.zeros(rows, 1, 1, device="cuda", dtype=torch.float32)
        args = (
            from_dlpack(_as_mkl(a), assumed_align=16),
            from_dlpack(b_ptrs, assumed_align=16).iterator,
            cutlass.Int32(n_half),
            cutlass.Int32(k),
            cutlass.Int64(k),
            OperandMajorMode.K,
            from_dlpack(ws, assumed_align=128).iterator,
            from_dlpack(_as_mkl(c_in), assumed_align=16),
            from_dlpack(_as_mkl(d), assumed_align=16),
            from_dlpack(offsets, assumed_align=4),
            from_dlpack(alpha, assumed_align=16),
            from_dlpack(beta, assumed_align=16),
            from_dlpack(prob, assumed_align=16),
            from_dlpack(dprob, assumed_align=16),
            cutlass.Float32(0.0),
            None,
            clusters,
            cu_stream,
        )
        compiled = cute.compile(kernel, *args)
        launch = [x for i, x in enumerate(args) if i not in (5, 16)]
        compiled(*launch)
        return d, dprob

    ws_ref = torch.zeros(k_ref.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    d_ref, dp_ref = run_k(k_ref, ws_ref)

    ws = torch.zeros(k_main.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    reset_streaming_signal_workspace(ws, k_main, all_complete=True)
    run_k(k_desc, ws)
    d_out, dp_out = run_k(k_main, ws)
    torch.cuda.synchronize()
    _assert_tensor_bitwise(d_out, d_ref, f"bf16 dglu {glu_layout} D")
    _assert_tensor_bitwise(dp_out, dp_ref, f"bf16 dglu {glu_layout} dprob")


@pytest.mark.L0
@pytest.mark.parametrize("glu_layout", ["interleaved_32", "gate_then_up"])
def test_mxfp8_dglu_prebuilt_discrete_descriptors(glu_layout):
    _skip_unless_sm100_or_sm103()
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.runtime import from_dlpack
    from cutlass.utils import HardwareInfo
    from cudnn.gemm.cutedsl.grouped.dglu.moe_blockscaled_grouped_gemm_dglu_dbias import (
        BlockScaledMoEGroupedGemmDgluDbiasKernel,
    )
    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import reset_streaming_signal_workspace
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    experts, n_half, k = 4, 256, 512
    blocks = [256, 0, 512, 256]
    rows = sum(blocks)
    cap = rows // 256
    g = torch.Generator(device="cuda").manual_seed(19)
    a, sfa = _make_mxfp8_tensor(rows, k, g)
    b_pairs = [_make_mxfp8_tensor(n_half, k, g) for _ in range(experts)]
    b_list = [p[0] for p in b_pairs]
    sfb_list = [p[1] for p in b_pairs]
    b_ptrs = _ptr_array(b_list)
    sfb_ptrs = _ptr_array(sfb_list)
    c_in = torch.randn(rows, 2 * n_half, generator=g, device="cuda", dtype=torch.bfloat16) * 0.25
    offsets = torch.tensor(blocks, device="cuda", dtype=torch.int32).cumsum(0).to(torch.int32)
    alpha = torch.ones(experts, device="cuda", dtype=torch.float32)
    beta = torch.ones(experts, device="cuda", dtype=torch.float32)
    prob = torch.rand(rows, 1, 1, generator=g, device="cuda")
    clusters = HardwareInfo().get_max_active_clusters(2)
    cu_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    common = dict(
        sf_vec_size=32,
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vectorized_f32=True,
        discrete_col_sfd=False,
        expert_cnt=experts,
        weight_mode=MoEWeightMode.DISCRETE,
        use_dynamic_sched=True,
        act_func="dswiglu",
        glu_layout=glu_layout,
        deterministic=True,
    )
    k_ref = BlockScaledMoEGroupedGemmDgluDbiasKernel(**common)
    k_desc = BlockScaledMoEGroupedGemmDgluDbiasKernel(**common, streaming_signal_capacity=cap, descriptors_only=True)
    k_main = BlockScaledMoEGroupedGemmDgluDbiasKernel(**common, streaming_signal_capacity=cap, descriptors_prebuilt=True)
    assert k_desc.get_workspace_bytes() == k_main.get_workspace_bytes()

    def run_k(kernel, ws):
        d = torch.full((rows, 2 * n_half), float("nan"), device="cuda", dtype=torch.bfloat16)
        dprob = torch.zeros(rows, 1, 1, device="cuda", dtype=torch.float32)
        args = (
            from_dlpack(_as_mkl(a), assumed_align=16),
            from_dlpack(b_ptrs, assumed_align=16).iterator,
            from_dlpack(sfb_ptrs, assumed_align=16).iterator,
            cutlass.Int32(n_half),
            cutlass.Int32(k),
            cutlass.Int64(k),
            OperandMajorMode.K,
            from_dlpack(ws, assumed_align=128).iterator,
            from_dlpack(_as_mkl(c_in), assumed_align=16),
            from_dlpack(_as_mkl(d), assumed_align=16),
            None,
            from_dlpack(sfa, assumed_align=16),
            None,
            None,
            None,
            None,
            from_dlpack(offsets, assumed_align=4),
            from_dlpack(alpha, assumed_align=16),
            from_dlpack(beta, assumed_align=16),
            from_dlpack(prob, assumed_align=16),
            from_dlpack(dprob, assumed_align=16),
            None,
            clusters,
            cu_stream,
        )
        compiled = cute.compile(kernel, *args)
        launch = [x for i, x in enumerate(args) if i not in (6, 22)]
        compiled(*launch)
        return d, dprob

    ws_ref = torch.zeros(k_ref.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    d_ref, dp_ref = run_k(k_ref, ws_ref)

    ws = torch.zeros(k_main.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    reset_streaming_signal_workspace(ws, k_main, all_complete=True)
    run_k(k_desc, ws)
    d_out, dp_out = run_k(k_main, ws)
    torch.cuda.synchronize()
    _assert_tensor_bitwise(d_out, d_ref, f"mxfp8 dglu {glu_layout} D")
    _assert_tensor_bitwise(dp_out, dp_ref, f"mxfp8 dglu {glu_layout} dprob")


@pytest.mark.L0
def test_quant_and_unfused_prebuilt_discrete_descriptors_n_chunk():
    _skip_unless_sm100_or_sm103()
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.runtime import from_dlpack
    from cutlass.utils import HardwareInfo
    from cudnn.gemm.cutedsl.grouped.moe_streaming_output_chunk_tile_scheduler import (
        StreamingOutputNotifyConfig,
        StreamingOutputNotifyMode,
        streaming_output_notify_capacity,
        streaming_output_notify_offsets,
    )
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode
    from cudnn.gemm.cutedsl.grouped.quant.grouped_gemm_quant import BlockScaledMoEGroupedGemmQuantKernel
    from cudnn.gemm.cutedsl.grouped.unfused.moe_grouped_gemm import MoEGroupedGemmBf16Kernel

    experts, n, k, n_chunk = 4, 512, 512, 256
    blocks = [256, 0, 512, 256]
    rows = sum(blocks)
    g = torch.Generator(device="cuda").manual_seed(23)
    offsets = torch.tensor(blocks, device="cuda", dtype=torch.int32).cumsum(0).to(torch.int32)
    alpha = torch.rand(experts, generator=g, device="cuda") + 0.5
    prob = torch.rand(rows, 1, 1, generator=g, device="cuda")
    clusters = HardwareInfo().get_max_active_clusters(2)
    cu_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    notify = StreamingOutputNotifyConfig(
        StreamingOutputNotifyMode.N_CHUNK,
        n_chunk,
        streaming_output_notify_capacity(n_chunk, n),
        caller_reset=True,
        clusters_beside_consumer=1,
    )

    # --- MXFP8 Quant ---
    a_fp8, sfa = _make_mxfp8_tensor(rows, k, g)
    b_pairs = [_make_mxfp8_tensor(n, k, g) for _ in range(experts)]
    b_ptrs = _ptr_array([p[0] for p in b_pairs])
    sfb_ptrs = _ptr_array([p[1] for p in b_pairs])
    q_common = dict(
        sf_vec_size=32,
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vectorized_f32=True,
        generate_sfd=False,
        discrete_col_sfd=False,
        enable_bias=False,
        expert_cnt=experts,
        weight_mode=MoEWeightMode.DISCRETE,
        use_dynamic_sched=True,
    )
    q_ref = BlockScaledMoEGroupedGemmQuantKernel(**q_common)
    q_desc = BlockScaledMoEGroupedGemmQuantKernel(**q_common, streaming_output_notify=notify, descriptors_only=True)
    q_main = BlockScaledMoEGroupedGemmQuantKernel(**q_common, streaming_output_notify=notify, descriptors_prebuilt=True)

    def run_q(kernel, ws):
        d = torch.full((rows, n), float("nan"), device="cuda", dtype=torch.bfloat16)
        d3 = from_dlpack(_as_mkl(d), assumed_align=16)
        args = (
            from_dlpack(_as_mkl(a_fp8), assumed_align=16),
            from_dlpack(b_ptrs, assumed_align=16).iterator,
            from_dlpack(sfb_ptrs, assumed_align=16).iterator,
            cutlass.Int32(n),
            cutlass.Int32(k),
            cutlass.Int64(k),
            OperandMajorMode.K,
            from_dlpack(ws, assumed_align=128).iterator,
            d3,
            d3,
            from_dlpack(sfa, assumed_align=16),
            None,
            None,
            None,
            None,
            from_dlpack(offsets, assumed_align=4),
            from_dlpack(alpha, assumed_align=16),
            None,
            None,
            from_dlpack(prob, assumed_align=16),
            clusters,
            cu_stream,
        )
        compiled = cute.compile(kernel, *args)
        launch = [x for i, x in enumerate(args) if i not in (6, 20)]
        compiled(*launch)
        return d

    ws_qref = torch.zeros(q_ref.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    d_qref = run_q(q_ref, ws_qref)

    q_offs = streaming_output_notify_offsets(q_main)
    ws_q = torch.zeros(q_offs["total_bytes"], device="cuda", dtype=torch.uint8)
    ws_q[q_offs["signal"] : q_offs["signal"] + 4 * q_offs["capacity"]].view(torch.int32).fill_(-1)
    run_q(q_desc, ws_q)
    d_qout = run_q(q_main, ws_q)
    torch.cuda.synchronize()
    _assert_tensor_bitwise(d_qout, d_qref, "mxfp8 quant N_CHUNK D")
    assert ws_q[q_offs["signal"] : q_offs["signal"] + 4 * (n // n_chunk)].view(torch.int32).tolist() == list(range(n // n_chunk))

    # --- BF16 Unfused ---
    a_bf16 = torch.randn(rows, k, generator=g, device="cuda", dtype=torch.bfloat16) * 0.25
    b_bf16 = [torch.randn(n, k, generator=g, device="cuda", dtype=torch.bfloat16) * 0.25 for _ in range(experts)]
    b_bf16_ptrs = _ptr_array(b_bf16)
    u_common = dict(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vectorized_f32=True,
        generate_c=False,
        enable_bias=False,
        expert_cnt=experts,
        weight_mode=MoEWeightMode.DISCRETE,
        use_dynamic_sched=True,
    )
    u_ref = MoEGroupedGemmBf16Kernel(**u_common)
    u_desc = MoEGroupedGemmBf16Kernel(**u_common, streaming_output_notify=notify, descriptors_only=True)
    u_main = MoEGroupedGemmBf16Kernel(**u_common, streaming_output_notify=notify, descriptors_prebuilt=True)

    def run_u(kernel, ws):
        d = torch.full((rows, n), float("nan"), device="cuda", dtype=torch.bfloat16)
        d3 = from_dlpack(_as_mkl(d), assumed_align=16)
        args = (
            from_dlpack(_as_mkl(a_bf16), assumed_align=16),
            from_dlpack(b_bf16_ptrs, assumed_align=16).iterator,
            cutlass.Int32(n),
            cutlass.Int32(k),
            cutlass.Int64(k),
            OperandMajorMode.K,
            from_dlpack(ws, assumed_align=128).iterator,
            d3,
            d3,
            from_dlpack(offsets, assumed_align=4),
            from_dlpack(alpha, assumed_align=16),
            None,
            from_dlpack(prob, assumed_align=16),
            clusters,
            cu_stream,
        )
        compiled = cute.compile(kernel, *args)
        launch = [x for i, x in enumerate(args) if i not in (5, 13)]
        compiled(*launch)
        return d

    ws_uref = torch.zeros(u_ref.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    d_uref = run_u(u_ref, ws_uref)

    u_offs = streaming_output_notify_offsets(u_main)
    ws_u = torch.zeros(u_offs["total_bytes"], device="cuda", dtype=torch.uint8)
    ws_u[u_offs["signal"] : u_offs["signal"] + 4 * u_offs["capacity"]].view(torch.int32).fill_(-1)
    run_u(u_desc, ws_u)
    d_uout = run_u(u_main, ws_u)
    torch.cuda.synchronize()
    _assert_tensor_bitwise(d_uout, d_uref, "bf16 unfused N_CHUNK D")
    assert ws_u[u_offs["signal"] : u_offs["signal"] + 4 * (n // n_chunk)].view(torch.int32).tolist() == list(range(n // n_chunk))


@pytest.mark.L0
def test_wgrad_prebuilt_discrete_descriptors():
    _skip_unless_sm100_or_sm103()
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    from cutlass.utils import HardwareInfo
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode, WGradInputOrder
    from cudnn.gemm.cutedsl.grouped.wgrad.moe_blockscaled_grouped_gemm_wgrad import (
        BlockScaledMoEGroupedGemmWgradKernel,
    )
    from cudnn.gemm.cutedsl.grouped.wgrad.moe_grouped_gemm_wgrad import MoEGroupedGemmWgradBF16Kernel

    experts, m, n = 4, 512, 512
    blocks = [256, 0, 512, 256]
    rows = sum(blocks)
    g = torch.Generator(device="cuda").manual_seed(29)
    offsets = torch.tensor(blocks, device="cuda", dtype=torch.int64).cumsum(0)
    clusters = HardwareInfo().get_max_active_clusters(2)
    cu_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    # --- BF16 Wgrad (discrete, trigger_then_wait_at_exit + caller scheduler_counter) ---
    a_bf16 = torch.randn(rows, m, generator=g, device="cuda", dtype=torch.bfloat16) * 0.25
    b_bf16 = torch.randn(rows, n, generator=g, device="cuda", dtype=torch.bfloat16) * 0.25
    a_view = a_bf16.T  # (m, rows) stride (1, m)
    b_view = b_bf16  # (rows, n) stride (n, 1)

    bf16_common = dict(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        accumulate_on_output=False,
        expert_cnt=experts,
        weight_mode=MoEWeightMode.DISCRETE,
        input_order=WGradInputOrder.Tensor2D,
        atomic_counter_claim=True,
    )
    w_ref = MoEGroupedGemmWgradBF16Kernel(**bf16_common)
    w_desc = MoEGroupedGemmWgradBF16Kernel(**bf16_common, descriptors_only=True)
    w_main = MoEGroupedGemmWgradBF16Kernel(
        **bf16_common,
        use_pdl=True,
        pdl_mode="trigger_then_wait_at_exit",
        descriptors_prebuilt=True,
    )
    assert w_desc.get_workspace_bytes() == w_main.get_workspace_bytes()

    def run_bf16_wgrad(kernel, out_list, ws, counter):
        out_ptrs = _ptr_array(out_list)
        tmpl = out_list[0]
        args = (
            from_dlpack(a_view, assumed_align=16),
            from_dlpack(b_view, assumed_align=16),
            from_dlpack(out_ptrs, assumed_align=16).iterator,
            from_dlpack(offsets, assumed_align=16),
            from_dlpack(ws, assumed_align=128),
            clusters,
            cu_stream,
        )
        kw = dict(out_single_expert=from_dlpack(tmpl, assumed_align=16), scheduler_counter=from_dlpack(counter, assumed_align=16))
        compiled = cute.compile(kernel, *args, **kw)
        compiled(
            args[0],
            args[1],
            args[2],
            args[3],
            args[4],
            args[6],
            out_single_expert=kw["out_single_expert"],
            scheduler_counter=kw["scheduler_counter"],
        )

    out_ref = [torch.zeros(m, n, device="cuda", dtype=torch.bfloat16) for _ in range(experts)]
    out_pre = [torch.zeros(m, n, device="cuda", dtype=torch.bfloat16) for _ in range(experts)]
    ws_wref = torch.zeros(w_ref.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    ctr_ref = torch.zeros(1, device="cuda", dtype=torch.int32)
    run_bf16_wgrad(w_ref, out_ref, ws_wref, ctr_ref)

    ws_w = torch.zeros(w_main.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    ctr_pre = torch.zeros(1, device="cuda", dtype=torch.int32)
    run_bf16_wgrad(w_desc, out_pre, ws_w, ctr_pre)
    # Run an ordinary kernel between descriptors_only and PDL trigger_then_wait_at_exit GEMM so helper is not its PDL primary.
    ctr_pre.zero_()
    run_bf16_wgrad(w_main, out_pre, ws_w, ctr_pre)
    torch.cuda.synchronize()
    for e in range(experts):
        _assert_tensor_bitwise(out_pre[e], out_ref[e], f"bf16 wgrad expert {e}")

    # --- MXFP8 Wgrad (discrete, trigger_then_wait_at_exit + caller scheduler_counter) ---
    a_fp8_col, sfa_col = _make_mxfp8_tensor(m, rows, g)
    b_fp8_col, sfb_col = _make_mxfp8_tensor(n, rows, g)
    # Make a_fp8_t (m, rows) stride (1, m) and b_fp8_t (rows, n) stride (n, 1) matching TE wgrad layout.
    a_w = a_fp8_col.T.contiguous().T  # (m, rows), stride (1, m)
    b_w = b_fp8_col.T.contiguous()  # (rows, n), stride (n, 1)
    sfa_w = sfa_col[: m * (rows // 32)].view(m, rows // 32)
    sfb_w = sfb_col[: n * (rows // 32)].view(n, rows // 32)

    fp8_common = dict(
        sf_vec_size=32,
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        accumulate_on_output=False,
        expert_cnt=experts,
        weight_mode=MoEWeightMode.DISCRETE,
        input_order=WGradInputOrder.Tensor2D,
        atomic_counter_claim=True,
    )
    wm_ref = BlockScaledMoEGroupedGemmWgradKernel(**fp8_common)
    wm_desc = BlockScaledMoEGroupedGemmWgradKernel(**fp8_common, descriptors_only=True)
    wm_main = BlockScaledMoEGroupedGemmWgradKernel(
        **fp8_common,
        use_pdl=True,
        pdl_mode="trigger_then_wait_at_exit",
        descriptors_prebuilt=True,
    )
    assert wm_desc.get_workspace_bytes() == wm_main.get_workspace_bytes()

    def run_mxfp8_wgrad(kernel, out_list, ws, counter):
        out_ptrs = _ptr_array(out_list)
        tmpl = out_list[0]
        args = (
            from_dlpack(a_w, assumed_align=16),
            from_dlpack(b_w, assumed_align=16),
            from_dlpack(sfa_w, assumed_align=16),
            from_dlpack(sfb_w, assumed_align=16),
            from_dlpack(out_ptrs, assumed_align=16).iterator,
            from_dlpack(offsets, assumed_align=16),
            from_dlpack(ws, assumed_align=128),
            clusters,
            cu_stream,
        )
        kw = dict(out_single_expert=from_dlpack(tmpl, assumed_align=16), scheduler_counter=from_dlpack(counter, assumed_align=16))
        compiled = cute.compile(kernel, *args, **kw)
        compiled(
            args[0],
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
            args[6],
            args[8],
            out_single_expert=kw["out_single_expert"],
            scheduler_counter=kw["scheduler_counter"],
        )

    mout_ref = [torch.zeros(m, n, device="cuda", dtype=torch.bfloat16) for _ in range(experts)]
    mout_pre = [torch.zeros(m, n, device="cuda", dtype=torch.bfloat16) for _ in range(experts)]
    ws_mref = torch.zeros(wm_ref.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    mctr_ref = torch.zeros(1, device="cuda", dtype=torch.int32)
    run_mxfp8_wgrad(wm_ref, mout_ref, ws_mref, mctr_ref)

    ws_m = torch.zeros(wm_main.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    mctr_pre = torch.zeros(1, device="cuda", dtype=torch.int32)
    run_mxfp8_wgrad(wm_desc, mout_pre, ws_m, mctr_pre)
    mctr_pre.zero_()
    run_mxfp8_wgrad(wm_main, mout_pre, ws_m, mctr_pre)
    torch.cuda.synchronize()
    for e in range(experts):
        _assert_tensor_bitwise(mout_pre[e], mout_ref[e], f"mxfp8 wgrad expert {e}")


@pytest.mark.L0
def test_cuda_graph_workspace_reuse_prebuilt_discrete_descriptors():
    """Two discrete weight sets share one workspace inside a single CUDA graph, replayed multiple times.

    Verifies that store_tma_desc(..., publish=True) + tensormap_ptr_for_copy(..., acquire=True) keep
    the tensormap proxy coherent across in-place descriptor overwrites during CUDA Graph replay.
    """
    _skip_unless_sm100_or_sm103()
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.runtime import from_dlpack
    from cutlass.utils import HardwareInfo
    from cudnn.gemm.cutedsl.grouped.glu.moe_blockscaled_grouped_gemm_glu_bias import (
        BlockScaledMoEGroupedGemmGluBiasKernel,
    )
    from cudnn.gemm.cutedsl.grouped.moe_kernel_helpers import reset_streaming_signal_workspace
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    experts, n, k = 4, 512, 512
    blocks = [256, 0, 512, 256]
    rows = sum(blocks)
    cap = rows // 256
    g = torch.Generator(device="cuda").manual_seed(37)
    a, sfa = _make_mxfp8_tensor(rows, k, g)

    b_pairs_a = [_make_mxfp8_tensor(n, k, g) for _ in range(experts)]
    b_pairs_b = [_make_mxfp8_tensor(n, k, g) for _ in range(experts)]
    b_ptrs_a, sfb_ptrs_a = _ptr_array([p[0] for p in b_pairs_a]), _ptr_array([p[1] for p in b_pairs_a])
    b_ptrs_b, sfb_ptrs_b = _ptr_array([p[0] for p in b_pairs_b]), _ptr_array([p[1] for p in b_pairs_b])

    offsets = torch.tensor(blocks, device="cuda", dtype=torch.int32).cumsum(0).to(torch.int32)
    alpha = torch.ones(experts, device="cuda", dtype=torch.float32)
    prob = torch.rand(rows, 1, 1, generator=g, device="cuda")
    clusters = HardwareInfo().get_max_active_clusters(2)

    common = dict(
        sf_vec_size=32,
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vectorized_f32=True,
        generate_sfd=False,
        discrete_col_sfd=False,
        enable_bias=False,
        expert_cnt=experts,
        weight_mode=MoEWeightMode.DISCRETE,
        use_dynamic_sched=True,
        glu_layout="gate_then_up",
    )
    k_ref = BlockScaledMoEGroupedGemmGluBiasKernel(**common)
    k_desc = BlockScaledMoEGroupedGemmGluBiasKernel(**common, streaming_signal_capacity=cap, descriptors_only=True)
    k_main = BlockScaledMoEGroupedGemmGluBiasKernel(**common, streaming_signal_capacity=cap, descriptors_prebuilt=True)

    c_a = torch.zeros(rows, n, device="cuda", dtype=torch.bfloat16)
    d_a = torch.zeros(rows, n // 2, device="cuda", dtype=torch.bfloat16)
    c_b = torch.zeros(rows, n, device="cuda", dtype=torch.bfloat16)
    d_b = torch.zeros(rows, n // 2, device="cuda", dtype=torch.bfloat16)
    shared_ws = torch.zeros(k_main.get_workspace_bytes(), device="cuda", dtype=torch.uint8)

    def compile_fn(kernel, b_p, sfb_p, c_t, d_t, ws_t, stream):
        cu_s = cuda.CUstream(stream.cuda_stream)
        args = (
            from_dlpack(_as_mkl(a), assumed_align=16),
            from_dlpack(b_p, assumed_align=16).iterator,
            from_dlpack(sfb_p, assumed_align=16).iterator,
            cutlass.Int32(n),
            cutlass.Int32(k),
            cutlass.Int64(k),
            OperandMajorMode.K,
            from_dlpack(ws_t, assumed_align=128).iterator,
            from_dlpack(_as_mkl(c_t), assumed_align=16),
            from_dlpack(_as_mkl(d_t), assumed_align=16),
            None,
            from_dlpack(sfa, assumed_align=16),
            None,
            None,
            None,
            None,
            from_dlpack(offsets, assumed_align=4),
            from_dlpack(alpha, assumed_align=16),
            from_dlpack(prob, assumed_align=16),
            None,
            clusters,
            cu_s,
        )
        return cute.compile(kernel, *args)

    def call_fn(compiled, b_p, sfb_p, c_t, d_t, ws_t, stream):
        cu_s = cuda.CUstream(stream.cuda_stream)
        compiled(
            from_dlpack(_as_mkl(a), assumed_align=16),
            from_dlpack(b_p, assumed_align=16).iterator,
            from_dlpack(sfb_p, assumed_align=16).iterator,
            cutlass.Int32(n),
            cutlass.Int32(k),
            cutlass.Int64(k),
            from_dlpack(ws_t, assumed_align=128).iterator,
            from_dlpack(_as_mkl(c_t), assumed_align=16),
            from_dlpack(_as_mkl(d_t), assumed_align=16),
            None,
            from_dlpack(sfa, assumed_align=16),
            None,
            None,
            None,
            None,
            from_dlpack(offsets, assumed_align=4),
            from_dlpack(alpha, assumed_align=16),
            from_dlpack(prob, assumed_align=16),
            None,
            cu_s,
        )

    # Eager references for weight set A and weight set B.
    s0 = torch.cuda.current_stream()
    ws_ref = torch.zeros(k_ref.get_workspace_bytes(), device="cuda", dtype=torch.uint8)
    fn_ref = compile_fn(k_ref, b_ptrs_a, sfb_ptrs_a, c_a, d_a, ws_ref, s0)
    c_ref_a, d_ref_a = torch.zeros_like(c_a), torch.zeros_like(d_a)
    c_ref_b, d_ref_b = torch.zeros_like(c_b), torch.zeros_like(d_b)
    call_fn(fn_ref, b_ptrs_a, sfb_ptrs_a, c_ref_a, d_ref_a, ws_ref, s0)
    call_fn(fn_ref, b_ptrs_b, sfb_ptrs_b, c_ref_b, d_ref_b, ws_ref, s0)
    torch.cuda.synchronize()
    assert not torch.equal(d_ref_a, d_ref_b), "weight sets A and B must produce distinct outputs"

    # Warm-up compile outside capture.
    fn_desc = compile_fn(k_desc, b_ptrs_a, sfb_ptrs_a, c_a, d_a, shared_ws, s0)
    fn_main = compile_fn(k_main, b_ptrs_a, sfb_ptrs_a, c_a, d_a, shared_ws, s0)
    reset_streaming_signal_workspace(shared_ws, k_main, all_complete=True)
    call_fn(fn_desc, b_ptrs_a, sfb_ptrs_a, c_a, d_a, shared_ws, s0)
    call_fn(fn_main, b_ptrs_a, sfb_ptrs_a, c_a, d_a, shared_ws, s0)
    torch.cuda.synchronize()

    # Capture A -> overwrite same workspace -> B inside one CUDA graph.
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(s0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(cap_stream):
        with torch.cuda.graph(graph, stream=cap_stream):
            reset_streaming_signal_workspace(shared_ws, k_main, all_complete=True)
            call_fn(fn_desc, b_ptrs_a, sfb_ptrs_a, c_a, d_a, shared_ws, cap_stream)
            call_fn(fn_main, b_ptrs_a, sfb_ptrs_a, c_a, d_a, shared_ws, cap_stream)
            reset_streaming_signal_workspace(shared_ws, k_main, all_complete=True)
            call_fn(fn_desc, b_ptrs_b, sfb_ptrs_b, c_b, d_b, shared_ws, cap_stream)
            call_fn(fn_main, b_ptrs_b, sfb_ptrs_b, c_b, d_b, shared_ws, cap_stream)

    for replay in range(3):
        c_a.zero_()
        d_a.zero_()
        c_b.zero_()
        d_b.zero_()
        graph.replay()
        torch.cuda.synchronize()
        _assert_tensor_bitwise(c_a, c_ref_a, f"cuda graph replay {replay} set A C")
        _assert_tensor_bitwise(d_a, d_ref_a, f"cuda graph replay {replay} set A D")
        _assert_tensor_bitwise(c_b, c_ref_b, f"cuda graph replay {replay} set B C")
        _assert_tensor_bitwise(d_b, d_ref_b, f"cuda graph replay {replay} set B D")
