# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.L0
def test_combine_push_requires_packed_byte_rows():
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_tensor

    from cudnn.moe_ep._megamoe_backend.cutedsl_src.communication.nvlink_domain.combine_push.role import CombinePushRole

    role = CombinePushRole(128, 3, 4, "bf16", warps=4, span_bytes=32 * 1024, experts=1, pad=128)
    width = role.row_bytes
    role.validate_src_pool(make_fake_tensor(cutlass.Uint8, (cute.sym_int(), width), (width, 1)))
    role.validate_src_pool(make_fake_tensor(cutlass.Int8, (2, width), (width, 1)))
    for stride in ((2 * width, 1), (2 * width, 2), (cute.sym_int(), 1)):
        with pytest.raises(ValueError, match="src_pool.*packed byte strides"):
            role.validate_src_pool(make_fake_tensor(cutlass.Uint8, (2, width), stride))
    with pytest.raises(ValueError, match="src_pool.*row width"):
        role.validate_src_pool(make_fake_tensor(cutlass.Uint8, (2, width // 2), (width, 1)))
    with pytest.raises(ValueError, match="src_pool.*byte tensor"):
        role.validate_src_pool(make_fake_tensor(cutlass.BFloat16, (2, width), (width, 1)))


@pytest.mark.L0
@pytest.mark.parametrize(
    "ring_blocks,gated_warps,release_percent,reject",
    [(1, 2, 100, True), (1, 2, 50, True), (1, 2, 1, False), (1, 1, 100, False), (0, 2, 100, False)],
    ids=["full", "positive-threshold", "zero-threshold", "ungated-worker", "no-ring"],
)
def test_token_comm_ring_requires_an_ungated_retirement_path(ring_blocks, gated_warps, release_percent, reject):
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.api import ImplDesc, ProblemDesc
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.communication.nvlink_domain.token_comm import TokenCommNonDeterministic
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.quant_def import CombineFormat

    problem = ProblemDesc(
        {
            "world_size": 4,
            "expert_count": 4,
            "topk": 3,
            "max_tokens_per_rank": 32,
            "hidden_size": 128,
            "quant_kind": "bf16",
            "combine_format": CombineFormat.parse("bf16"),
            "apply_topk_at_fc1": False,
        }
    )
    impl = ImplDesc(
        {
            "token_padding_block": 128,
            "sf_padding_block": 128,
            "tokens_per_fc1_ready_slot": 128,
            "fc2_done_signals_per_token_tile": 1,
            "promised_launchable_sm_count": 2,
            "token_in_flag_batch": 1,
            "token_back_mode": "standalone_warps",
            "token_back_schedule_mode": "atomic_counter",
            "token_back_ready_granularity": "token_tile",
            "reduce_topk_in_kernel": False,
            "comm_cta_count": 1,
            "comm_warps": (2, 2),
            "ring_token_blocks": ring_blocks,
            "ring_retire_region": "retire",
            "ring_retire_threshold": 128,
            "combine_gated_warps": gated_warps,
            "combine_gate_release_percent": release_percent,
        }
    )
    if reject:
        with pytest.raises(ValueError, match="ring holding FC2 output"):
            TokenCommNonDeterministic(problem, impl)
    else:
        TokenCommNonDeterministic(problem, impl)


@pytest.mark.L0
def test_padded_route_pool_counts_repeated_experts():
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.helpers.utils import worst_case_padded_rows

    # Four ranks send 32 tokens each, each with three routes to the same expert.
    assert worst_case_padded_rows(4 * 32, local_experts=1, topk=3, padding_block=128) == 384
    # Placing one route on a second expert incurs a separate padding block.
    assert worst_case_padded_rows(4 * 32, local_experts=2, topk=3, padding_block=128) == 512
    assert worst_case_padded_rows(0, local_experts=2, topk=3, padding_block=128) == 0


@pytest.mark.L0
@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("k_major", [False, True], ids=["row-major", "k-major"])
@pytest.mark.parametrize("quant_type", ["mxfp8_e4m3", "mxfp8_e5m2"])
def test_column_requant_raises_no_dsl_deprecations(k_major, quant_type):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    import torch
    from cutlass.base_dsl.version_info import CUDA_VERSION
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    if CUDA_VERSION.major < 13:
        pytest.skip("column requant uses scaled FP8 conversions unavailable in the CUDA 12 compiler")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("column requant requires SM100-family or SM107")
    dtype = torch.float8_e4m3fn if quant_type == "mxfp8_e4m3" else torch.float8_e5m2
    rows, hidden = 256, 256
    src = torch.ones((rows, hidden), dtype=dtype, device="cuda")
    src_sf = torch.full((rows * hidden // 32,), 127, dtype=torch.uint8, device="cuda")
    sizes = torch.full((2,), rows // 2, dtype=torch.int32, device="cuda")
    dst = torch.empty_like(src)
    dst_sf = torch.full_like(src_sf, 255)
    operands = (src, src_sf, sizes, dst, dst_sf)
    args = [from_dlpack(t, assumed_align=16, enable_tvm_ffi=True) for t in operands]
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.helpers.mxfp8_col_requant import Mxfp8ColRequant

    kernel = Mxfp8ColRequant(hidden, 2, rows, quant_type, num_persistent_ctas=1, dst_k_major=k_major)
    compiled = cute.compile(kernel, *args, make_fake_stream(use_tvm_ffi_env_stream=False), options="--enable-tvm-ffi")
    compiled(*operands, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize()
    # Uniform unit inputs make the blocked scale-factor order immaterial.
    scale = torch.exp2(dst_sf.float() - 127)
    torch.testing.assert_close(dst.float().reshape(-1, 32) * scale[:, None], torch.ones((rows * hidden // 32, 32), device="cuda"), rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.host_only(107)
@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("quant_type", ["mxfp8_e4m3", "mxfp8_e5m2"])
def test_wgrad_compile_raises_no_dsl_deprecations(quant_type):
    import cutlass
    import cutlass.cute as cute
    from cutlass.base_dsl.version_info import CUDA_VERSION
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_ptr

    if (CUDA_VERSION.major, CUDA_VERSION.minor) < (13, 4):
        pytest.skip("SM107 requires a DSL compiler >= CUDA 13.4")
    from cudnn._cutlass_compat import AddressSpace
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.kernel_src.rubin.training.mega.combine_wgrad.wgrad_role import wgrad_descriptors
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.kernel_src.rubin.training.traditional.wgrad.block_scaled_moe_wgrad_kernel import BlockScaledMoeWgradKernel

    def tensor(dtype, shape, order, align=16):
        return make_fake_compact_tensor(dtype, shape, stride_order=order, assumed_align=align)

    for problem, implementation in wgrad_descriptors(experts=2, hidden=512, intermediate=512, quant_kind=quant_type, pool_padding=256):
        kernel = BlockScaledMoeWgradKernel(problem, implementation)
        m, n, k = kernel.hidden, kernel.intermediate, 256
        a_order = (1, 0) if kernel.a_major_mode == OperandMajorMode.K else (0, 1)
        b_order = (0, 1) if kernel.b_major_mode == OperandMajorMode.K else (1, 0)
        cute.compile(
            kernel,
            mat_a=tensor(kernel.a_dtype, (m, k), a_order),
            mat_b=tensor(kernel.b_dtype, (k, n), b_order),
            scale_a=tensor(kernel.sf_dtype, (m, k // 32), (1, 0)),
            scale_b=tensor(kernel.sf_dtype, (n, k // 32), (1, 0)),
            output=tensor(cutlass.BFloat16, (2, m, n), (2, 1, 0)),
            expert_token_prefix_sum=tensor(cutlass.Int32, (2,), (0,), 4),
            local_workspace=make_ptr(cutlass.Uint8, 0, AddressSpace.gmem, assumed_align=128),
            stream=make_fake_stream(),
            global_scale_a=None,
            global_scale_b=None,
            options="--gpu-arch=sm_107a --enable-tvm-ffi",
        )
