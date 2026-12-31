# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.cpu_only_test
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


@pytest.mark.cpu_only_test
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


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_padded_route_pool_counts_repeated_experts():
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.helpers.utils import worst_case_padded_rows

    # Four ranks send 32 tokens each, each with three routes to the same expert.
    assert worst_case_padded_rows(4 * 32, local_experts=1, topk=3, padding_block=128) == 384
    # Placing one route on a second expert incurs a separate padding block.
    assert worst_case_padded_rows(4 * 32, local_experts=2, topk=3, padding_block=128) == 512
    assert worst_case_padded_rows(0, local_experts=2, topk=3, padding_block=128) == 0


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_megamoe_factory_is_private():
    from importlib.util import find_spec

    import cudnn.moe_ep
    import cudnn.ops

    assert cudnn.MoeEp is cudnn.moe_ep.MoeEp
    assert not hasattr(cudnn.ops, "BatchInvariantMegaMoE")
    assert not hasattr(cudnn.moe_ep, "BatchInvariantMegaMoE")
    assert find_spec("cudnn.moe_ep.megamoe") is None


def _bi_problem(kind, **overrides):
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.api import ProblemDesc

    fields = dict(
        quant_kind=kind,
        batch_invariant=True,
        expert_count=4,
        intermediate_gateup_size=1024,
        hidden_size=512,
        topk=2,
        world_size=2,
        max_tokens_per_rank=128,
    )
    return ProblemDesc(fields | overrides)


@pytest.fixture
def bi_factory(monkeypatch):
    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import require_megamoe_cutedsl

    try:
        require_megamoe_cutedsl()
    except RuntimeError as error:
        pytest.skip(str(error))

    from cutlass.base_dsl import Arch
    from cutlass.cutlass_dsl import CuTeDSL

    from cudnn.moe_ep._megamoe_backend.cutedsl_src.batch_invariant import BatchInvariantMegaMoE

    monkeypatch.setattr(CuTeDSL._get_dsl(), "get_arch_enum", lambda: Arch.from_string("sm_107a"))
    return BatchInvariantMegaMoE


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("kind", ["nvfp4", "mxfp4", "mxfp4_mxfp8", "bf16_nvfp4", "bf16_mxfp8_e4m3", "bf16_mxfp8_e5m2"])
def test_megamoe_inference_only_formats_reject_training(bi_factory, kind):
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.api import ImplDesc

    problem = _bi_problem(kind)
    impl = ImplDesc(dict(launch_cluster_count=8))
    with pytest.raises(ValueError, match="only has an inference kernel"):
        bi_factory(problem, impl, is_inference=False)
    with pytest.raises(ValueError, match="cannot emit training outputs"):
        bi_factory(problem, ImplDesc({**impl, "generate_c": True}))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_megamoe_rejects_incompatible_descriptors(bi_factory):
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.api import ImplDesc

    impl = ImplDesc(dict(launch_cluster_count=8))
    for options, message in [
        (dict(batch_invariant=False), "batch_invariant=True"),
        (dict(topk=5), "topk"),
        (dict(world_size=3), "equal expert shards"),
        (dict(max_recv_size_per_rank=511), "receive capacity"),
        (dict(max_recv_size_per_rank=511, data_token_capacity=1024), "max_recv_size_per_rank"),
        (dict(data_token_capacity=512), "data_token_capacity"),
    ]:
        with pytest.raises(ValueError, match=message):
            bi_factory(_bi_problem("mxfp8_e4m3", **options), impl)
    with pytest.raises(ValueError, match="implementation"):
        bi_factory(_bi_problem("nvfp4"), ImplDesc({**impl, "implementation": "legacy"}))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_megamoe_mxfp8_uses_training_forward_for_genphase(bi_factory):
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.api import ImplDesc

    problem = _bi_problem("mxfp8_e4m3")
    impl = ImplDesc(dict(launch_cluster_count=8, implementation="genphase", enable_col_quant=True))
    train = bi_factory(problem, impl, is_inference=False)
    rollout = bi_factory(problem, impl)
    assert type(train) is type(rollout)
    assert train.generate_c and train.enable_col_quant and not train.col_quant.dst_k_major
    assert not (rollout.generate_c or rollout.enable_col_quant)
    assert rollout.name() != train.name()
    assert rollout.cluster_shape_mn == train.cluster_shape_mn == (2, 1)
    assert impl["enable_col_quant"]
    with pytest.raises(ValueError, match="fuse_routed_col_quant"):
        bi_factory(problem, ImplDesc({**impl, "fuse_routed_col_quant": True}), is_inference=False)
