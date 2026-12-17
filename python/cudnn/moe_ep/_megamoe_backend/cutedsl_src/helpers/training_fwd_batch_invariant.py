# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Numerical contract of the MXFP8 MegaMoE rollout and training forward kernels."""

import cutlass

from ..api import ImplDesc, ProblemDesc
from ..communication.token_protocol import TokenSrcMetadata


def validate_training_fwd_batch_invariant(problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
    """Validate the MXFP8 forward arithmetic shared by rollout and training."""
    if problem_desc["quant_kind"] not in ("mxfp8_e4m3", "mxfp8_e5m2") or problem_desc["combine_format"].name != "bf16":
        raise ValueError("batch_invariant requires MXFP8 E4M3 or E5M2 operands and BF16 combine.")
    hidden, gateup = problem_desc["hidden_size"], problem_desc["intermediate_gateup_size"]
    if hidden <= 0 or hidden % 128 or gateup <= 0 or gateup % 512:
        raise ValueError("batch_invariant requires positive hidden and intermediate sizes divisible by 128 and 256 respectively.")
    world_size, topk = problem_desc["world_size"], problem_desc["topk"]
    if not 1 <= world_size <= TokenSrcMetadata.MAX_RANKS:
        raise ValueError(f"batch_invariant requires world_size in [1, {TokenSrcMetadata.MAX_RANKS}].")
    experts = problem_desc["expert_count"]
    if experts % world_size or not 1 <= topk <= min(32, experts):
        raise ValueError("batch_invariant requires equally sharded experts and 1 <= topk <= min(32, expert_count).")
    route_capacity = world_size * problem_desc["max_tokens_per_rank"] * topk
    # The token router validates the padded pool size when physical capacity is specified.
    if problem_desc.get("data_token_capacity") is None:
        logical_capacity = problem_desc.get("max_recv_size_per_rank")
        if logical_capacity is None or logical_capacity < route_capacity:
            raise ValueError(
                "batch_invariant requires receive capacity for every route (world_size * max_tokens_per_rank * topk)."
            )

    # Only auxiliary stores and physical weight storage vary between roles.
    # Both publication batch sizes below use the same per-slot BF16 stores.
    fixed = {
        "mma_tiler_mnk": (256, 256, 128),
        "cluster_shape_mnk": (2, 1, 1),
        "use_2cta_instrs": True,
        "acc_dtype": cutlass.Float32,
        "sf_vec_size": 32,
        "token_padding_block": 128,
        "sf_padding_block": 128,
        "schedule_mode": "grouped",
        "load_balance_mode": "static",
        "group_hint": impl_desc["launch_cluster_count"],
        "force_static_sched": True,
        "clc_bundle_size": None,
        "num_sched_stages": None,
        "fallback_cluster_shape_mn": None,
        "token_back_mode": "epi_warps",
        "flag_batch": 1,
        "fc2_in_kernel_topk_reduce": False,
        "skip_topk_reduce": False,
        "act_func": "swiglu",
        "use_stg_fc1": False,
        "use_stg_fc1_c": False,
        "fc2_use_bulk": False,
        "fc2_tma_stages": None,
        "gate_up_interleaved": True,
    }
    for name, value in fixed.items():
        if impl_desc.get(name, value) != value:
            raise ValueError(f"batch_invariant requires {name}={value!r}, got {impl_desc[name]!r}.")
    if impl_desc["epi_flag_batch"] not in ((1, 1), (4, 2)):
        raise ValueError("batch_invariant requires epi_flag_batch=(1, 1) or (4, 2).")
