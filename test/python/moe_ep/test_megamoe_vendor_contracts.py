# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.host_only_test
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


@pytest.mark.host_only_test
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


@pytest.mark.host_only_test
@pytest.mark.L0
def test_padded_route_pool_counts_repeated_experts():
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.helpers.utils import worst_case_padded_rows

    # Four ranks send 32 tokens each, each with three routes to the same expert.
    assert worst_case_padded_rows(4 * 32, local_experts=1, topk=3, padding_block=128) == 384
    # Placing one route on a second expert incurs a separate padding block.
    assert worst_case_padded_rows(4 * 32, local_experts=2, topk=3, padding_block=128) == 512
    assert worst_case_padded_rows(0, local_experts=2, topk=3, padding_block=128) == 0
