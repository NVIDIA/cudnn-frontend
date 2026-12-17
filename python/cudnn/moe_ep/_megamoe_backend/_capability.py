# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capability policy for the private MegaMoE execution backend.

Inputs reaching this module already satisfy the public :mod:`cudnn.moe_ep`
contract.  These checks only describe the subset that the current MegaMoE
implementation can execute; they must run before runtime initialization,
allocation, compilation, or collectives.
"""

from __future__ import annotations

import torch

from .._config import ResolvedMoeEpConfig
from .._contracts import _ForwardCall
from .._types import BlockScaledTensor, MoeFormat
from .mxfp8._arch import inference_architecture_for

# The vendored routing metadata record (``TokenSrcMetadata``) stores the
# source token index in 16 bits; its communication component rejects larger
# per-rank token capacities when the kernel is constructed.
_MAX_TOKENS_PER_RANK = 1 << 16
# The same record packs the source rank into 8 bits without masking, so a
# larger expert-parallel group would silently misroute. Repeat the vendored
# router's bound here before workspace allocation and runtime collectives.
_MAX_EP_SIZE = 1 << 8
# The vendored FC2 bulk-store epilogue checks these only when the kernel is
# compiled (after workspace allocation): bulk stores need whole FC2 CTA tiles
# (mma_tiler N = 256), and the staging depth is capped by the store path --
# 128 B peer UBLKs under epi_warps (four BF16 or two MXFP8 issues per tile) or
# eight 32-column TMA subtiles under dispatch token-back.
_FC2_BULK_HIDDEN_MULTIPLE = 256
_FC2_BULK_EPI_WARPS_MAX_STAGES = {MoeFormat.BF16: 4, MoeFormat.MXFP8: 2}
_FC2_BULK_DISPATCH_MAX_STAGES = 8


def _validate_operand(name, tensor, operand_format: MoeFormat) -> None:
    if isinstance(tensor, BlockScaledTensor):
        if tensor.format is operand_format:
            return
        raise NotImplementedError(f"MoeEp MegaMoE requires {name}.format={operand_format.value!r}, got {tensor.format.value!r}")
    if tensor.dtype not in {
        torch.bfloat16,
        torch.float16,
        torch.float32,
    }:
        raise NotImplementedError(f"MoeEp MegaMoE {name} staging supports BF16, FP16, " f"or FP32 plain tensors, got {tensor.dtype}")


def _validate_inference_device(device: torch.device, *, batch_invariant: bool = False) -> None:
    if device.type != "cuda":
        raise NotImplementedError(f"MoeEp MegaMoE backend requires a CUDA device, got {device}")

    inference_architecture_for(torch.cuda.get_device_capability(device), batch_invariant=batch_invariant)


def _is_cuda_stream_capturing(device: torch.device) -> bool:
    """Return capture state for the request device."""

    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def validate_config(config: ResolvedMoeEpConfig) -> None:
    """Reject static configurations outside the current MegaMoE milestone."""

    model = config.public_config.model
    parallel = config.public_config.parallel
    data_path = config.public_config.data_path
    if config.topology.ep_size > _MAX_EP_SIZE:
        raise NotImplementedError(
            "MoeEp MegaMoE MXFP8 routing metadata stores the source rank in 8 bits; "
            f"the expert-parallel size must be <= {_MAX_EP_SIZE}, got {config.topology.ep_size}"
        )
    if data_path.output_format is not MoeFormat.BF16:
        raise NotImplementedError("MoeEp training MegaMoE supports output_format='bf16' only")
    supported_combine_formats = {
        MoeFormat.BF16,
        MoeFormat.MXFP8,
    }
    if data_path.combine_format not in supported_combine_formats:
        raise NotImplementedError("MoeEp training MegaMoE supports combine_format='bf16' " "or 'mxfp8'")
    if parallel.max_tokens_per_rank is None:
        raise NotImplementedError("MoeEp MegaMoE backend requires an explicit max_tokens_per_rank")
    if parallel.max_tokens_per_rank == 0:
        raise NotImplementedError("MoeEp MegaMoE MXFP8 execution requires " "max_tokens_per_rank to be positive")
    if parallel.max_tokens_per_rank > _MAX_TOKENS_PER_RANK:
        raise NotImplementedError(
            "MoeEp MegaMoE MXFP8 routing metadata stores the source token index in 16 bits; "
            f"max_tokens_per_rank must be <= {_MAX_TOKENS_PER_RANK}, got {parallel.max_tokens_per_rank}"
        )
    if model.hidden_size % 128:
        raise NotImplementedError("MoeEp MegaMoE MXFP8 kernel currently requires hidden_size " f"to be divisible by 128, got {model.hidden_size}")
    if model.intermediate_size % 256:
        raise NotImplementedError("MoeEp MegaMoE MXFP8 kernel currently requires intermediate_size " f"to be divisible by 256, got {model.intermediate_size}")
    if model.top_k > 32:
        raise NotImplementedError("MoeEp MegaMoE MXFP8 dispatch currently requires top_k <= 32")
    if not data_path.apply_topk_in_fc1:
        raise NotImplementedError("MoeEp MegaMoE requires apply_topk_in_fc1=True")
    if config.public_config.batch_invariant:
        if data_path.combine_format is not MoeFormat.BF16:
            raise NotImplementedError("batch_invariant requires combine_format='bf16'")
        if (parallel.token_padding_size, parallel.sf_padding_size) != (128, 128):
            raise NotImplementedError("batch_invariant requires token_padding_size=128 and sf_padding_size=128")
        capacity = config.receive_capacity
        if capacity.physical_recv_pool_rows < max(capacity.training_required_padded_rows, capacity.inference_required_padded_rows):
            raise ValueError("batch_invariant requires physical_recv_pool_rows sufficient for every route; use None for the full receive pool")
    for name, tuning in (
        ("inference_tuning", config.public_config.inference_tuning),
        ("training_forward_tuning", config.public_config.training_forward_tuning),
    ):
        if config.public_config.batch_invariant:
            for knob, expected in (
                ("scheduling", "static"),
                ("mixed_cga", False),
                ("fc2_bulk_store", "off"),
                ("token_back_mode", "epi_warps"),
                ("token_in_flag_batch", 1),
            ):
                if getattr(tuning, knob) != expected:
                    raise NotImplementedError(f"batch_invariant requires {name}.{knob}={expected!r}")
            if tuning.epi_flag_batch not in ((1, 1), (4, 2)):
                raise NotImplementedError(f"batch_invariant requires {name}.epi_flag_batch=(1, 1) or (4, 2)")
        if tuning.fc2_bulk_store == "off":
            continue
        if model.hidden_size % _FC2_BULK_HIDDEN_MULTIPLE:
            raise NotImplementedError(f"{name}.fc2_bulk_store requires hidden_size divisible by " f"{_FC2_BULK_HIDDEN_MULTIPLE}, got {model.hidden_size}")
        if tuning.fc2_bulk_store == "auto":
            continue
        if tuning.token_back_mode == "epi_warps":
            max_stages = _FC2_BULK_EPI_WARPS_MAX_STAGES[data_path.combine_format]
        else:
            max_stages = _FC2_BULK_DISPATCH_MAX_STAGES
        if tuning.fc2_bulk_store > max_stages:
            raise NotImplementedError(
                f"{name}.fc2_bulk_store={tuning.fc2_bulk_store} exceeds the {max_stages}-stage limit for "
                f"token_back_mode={tuning.token_back_mode!r} with combine_format={data_path.combine_format.value!r}"
            )


def validate_training_config(config: ResolvedMoeEpConfig) -> None:
    """Reject rank-deduplication capacities outside the packed route format."""
    padded_rows = config.receive_capacity.training_required_padded_rows
    if config.public_config.training_backward_tuning._effective_input_dedup_mode == "rank" and padded_rows >= 1 << 22:
        raise NotImplementedError(f"MoeEp training backward rank input deduplication requires padded receive capacity < 2**22 rows, got {padded_rows}")


def validate_request(
    config: ResolvedMoeEpConfig,
    request: _ForwardCall,
) -> None:
    """Reject valid requests outside the current MegaMoE input/device family."""

    for name, tensor in (
        ("activation", request.activation),
        ("fc1_weight", request.fc1_weight),
        ("fc2_weight", request.fc2_weight),
    ):
        _validate_operand(name, tensor, config.public_config.data_path.operand_format)

    _validate_inference_device(request.device, batch_invariant=config.public_config.batch_invariant)


__all__ = [
    "validate_config",
    "validate_request",
]
