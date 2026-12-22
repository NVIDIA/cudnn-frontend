# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Blackwell backward combine placement shared by the DGrad and WGrad constructors."""

from typing import NamedTuple


def resolve_push_clusters(combine_mode, push_clusters):
    if combine_mode == "in_dgrad":
        if push_clusters is not None:
            raise ValueError("push_clusters requires combine_mode='in_wgrad'")
        return None
    if combine_mode != "in_wgrad":
        raise ValueError(f"Unsupported Blackwell combine_mode: {combine_mode!r}")
    if push_clusters is None:
        return 1
    if type(push_clusters) is not int or push_clusters < 1:
        raise ValueError("push_clusters must be a positive integer")
    return push_clusters


class B300BackwardRecipe(NamedTuple):
    baseline_hint: int
    baseline_cluster_n: int
    fused_hint: int
    fused_cluster_n: int
    push_clusters: int
    chains_per_warp: int


# Winners by complete backward graph latency, grouped by (hidden, intermediate, global experts, top-k), EP and tokens/rank.
_B300_RECIPES = {
    (4096, 1024, 512, 10): {
        (4, 4096): B300BackwardRecipe(128, 1, 512, 1, 8, 3),
        (4, 8192): B300BackwardRecipe(128, 1, 512, 1, 12, 3),
        (4, 16384): B300BackwardRecipe(128, 1, 128, 1, 16, 3),
        (4, 32768): B300BackwardRecipe(128, 1, 128, 1, 16, 3),
        (4, 65536): B300BackwardRecipe(512, 1, 512, 2, 6, 3),
        (8, 4096): B300BackwardRecipe(128, 1, 512, 1, 12, 3),
        (8, 8192): B300BackwardRecipe(128, 1, 512, 1, 12, 3),
        (8, 16384): B300BackwardRecipe(128, 1, 512, 2, 10, 3),
        (8, 32768): B300BackwardRecipe(128, 2, 512, 1, 16, 3),
        (8, 65536): B300BackwardRecipe(512, 1, 512, 2, 6, 3),
    },
    (7168, 3072, 384, 6): {
        (4, 4096): B300BackwardRecipe(512, 1, 128, 1, 4, 2),
        (4, 8192): B300BackwardRecipe(128, 1, 128, 1, 4, 2),
        (4, 16384): B300BackwardRecipe(128, 1, 128, 1, 8, 1),
        (4, 32768): B300BackwardRecipe(128, 1, 128, 1, 8, 2),
        (4, 65536): B300BackwardRecipe(128, 1, 128, 1, 8, 2),
        (8, 4096): B300BackwardRecipe(128, 1, 128, 1, 4, 2),
        (8, 8192): B300BackwardRecipe(128, 1, 128, 1, 4, 2),
        (8, 16384): B300BackwardRecipe(128, 1, 128, 1, 8, 1),
        (8, 32768): B300BackwardRecipe(128, 1, 128, 1, 6, 2),
        (8, 65536): B300BackwardRecipe(128, 1, 128, 1, 12, 2),
    },
}


def b300_backward_recipe(hidden, intermediate, experts, topk, ep, tokens):
    return _B300_RECIPES.get((hidden, intermediate, experts, topk), {}).get((ep, tokens))
