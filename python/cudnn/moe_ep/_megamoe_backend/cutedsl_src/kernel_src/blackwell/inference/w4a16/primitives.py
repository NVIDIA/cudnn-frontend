# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared transport, tile contracts and scheduling ABI used by W4A16."""

from ....._deps.pre_unification.common.target_arch import get_cutedsl_target_arch
from ....._deps.pre_unification.common.workspace import (
    _GridSyncSlotCount,
    _NvlinkSlotCount,
    _RegionSpec,
    _layout_regions,
    _round_up,
)
from ....._deps.pre_unification.comm.flag_batch import GpuReleaseFlagBatchTracker
from ....._deps.pre_unification.comm.sym_buffer import SymBufferDeviceBase, SymBufferHost
from ....._deps.pre_unification.comm.token_comm import (
    CombineFormat,
    TokenCommArgs,
    TokenInPullTokenBackPush,
    TokenSrcMetadata,
)
from ....._deps.pre_unification.moe_nvfp4_swapab.contract import Contract, FunctionMapping, Space, eval_function_mapping
from ....._deps.pre_unification.moe_nvfp4_swapab.custom_ext import SwapABSwigluFp4Fc12SchedExtension
from ....._deps.pre_unification.moe_nvfp4_swapab.fc1_fc2_fuse_sched import BlockPhase, MoEFusedFc12SchedulerParams
from ....._deps.pre_unification.moe_nvfp4_swapab.moe_persistent_scheduler import MoESchedConsumer, MoESchedExtension
from ....._deps.pre_unification.moe_nvfp4_swapab.moe_utils import spin_wait

from .....helpers.iket_compat import iket

__all__ = [
    "BlockPhase",
    "CombineFormat",
    "Contract",
    "FunctionMapping",
    "GpuReleaseFlagBatchTracker",
    "MoEFusedFc12SchedulerParams",
    "MoESchedConsumer",
    "MoESchedExtension",
    "Space",
    "SwapABSwigluFp4Fc12SchedExtension",
    "SymBufferDeviceBase",
    "SymBufferHost",
    "TokenCommArgs",
    "TokenInPullTokenBackPush",
    "TokenSrcMetadata",
    "_GridSyncSlotCount",
    "_NvlinkSlotCount",
    "_RegionSpec",
    "_layout_regions",
    "_round_up",
    "eval_function_mapping",
    "get_cutedsl_target_arch",
    "iket",
    "spin_wait",
]
