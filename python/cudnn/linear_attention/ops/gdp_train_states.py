# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host side of ``train_states``, the state series of the stateless ``gated_delta_product(..., call_invariant=True)`` call:
the buffer's size, each sequence's rows, and the checks that need no value from the device.  The forward's own launch
writes the fp32 state each 64-token block of each sequence starts from (``frost/kernel/gdn_prefill_f16.py``); the row
layout is the one ``gdp_bwd`` takes as ``state_checkpoints`` at ``checkpoint_every_n_tokens = 64 * num_householder``."""

from typing import List, Sequence

import torch

from cudnn._buffer_utils import check_buffers_disjoint
from ..frost.common.gdp_slot import BLOCK_TOKENS, KEY_DIM, STEPS, VALUE_DIM, block_start_rows

NAME = "gated_delta_product"


def train_state_slots(total_tokens: int, num_sequences: int) -> int:
    """Rows ``train_states`` needs for a call of ``total_tokens`` tokens in ``num_sequences`` sequences, however the
    tokens are split: a sequence of ``L`` tokens stores ``ceil(L / 64)`` rows."""
    T, N = int(total_tokens), int(num_sequences)
    if T < 0 or N < 0:
        raise ValueError(f"{NAME}: train_states is sized by non-negative counts, got {T} tokens in {N} sequences")
    return block_start_rows(T, N)


def train_state_rows(seq_lens: Sequence[int]) -> List[List[int]]:
    """Per sequence, its ``train_states`` rows in order: row ``j`` holds the state in front of its token ``64 * j`` (the
    zero state for ``j = 0``).  An empty sequence has no row."""
    rows, used = [], 0
    for length in seq_lens:
        blocks = (int(length) + BLOCK_TOKENS - 1) // BLOCK_TOKENS
        rows.append(list(range(used, used + blocks)))
        used += blocks
    return rows


OPERAND_NAMES = ("q", "k", "v", "g", "beta", "cu_seqlens", "a_log", "dt_bias")
IS_NEG = torch.Tensor.is_neg


def refuse_train_states_flags(train_states, operands) -> None:
    """The checks a launcher signature does not hold, over the call's tensors in ``OPERAND_NAMES`` order: ``TypeError``
    for a non-tensor, ``NotImplementedError`` for grad or the lazy negative bit (on the buffer and on what the kernels read)."""
    if not isinstance(train_states, torch.Tensor):
        raise TypeError(f"{NAME}: train_states must be a torch.Tensor, got {type(train_states).__name__}")
    if train_states.is_neg():
        raise NotImplementedError(f"{NAME}: train_states is written as stored bytes and cannot carry the lazy negative bit")
    try:
        lazy = True in map(IS_NEG, operands[:6]) or (operands[6] is not None and operands[6].is_neg()) or (operands[7] is not None and operands[7].is_neg())
    except (TypeError, AttributeError):  # a non-tensor operand fails in the op's own checks
        lazy = False
    if lazy:
        name = next(name for name, t in zip(OPERAND_NAMES, operands) if isinstance(t, torch.Tensor) and t.is_neg())
        raise NotImplementedError(
            f"{NAME}: a call with train_states reads the stored bytes of {name}, and the values of a tensor with the lazy negative bit "
            f"(is_neg()) are their negation; pass {name}.resolve_neg()"
        )
    if torch.is_grad_enabled():
        if train_states.requires_grad:
            raise NotImplementedError(f"{NAME}: train_states is written in place and cannot require grad")
        grad = None
        try:
            for t in operands:
                if t is not None and t.requires_grad:
                    grad = t
                    break
        except AttributeError:  # a non-tensor operand fails in the op's own checks
            pass
        if grad is not None:
            name = OPERAND_NAMES[[id(x) for x in operands].index(id(grad))]
            raise NotImplementedError(
                f"{NAME}: a call with train_states is forward only ({name} requires grad): call it under torch.no_grad() or detach the "
                f"operand, and run the backward on the saved states"
            )


def check_train_states(train_states, q, heads_out: int, num_sequences: int, num_householder: int, written, read) -> None:
    """Validate ``train_states`` from shapes, dtypes, strides and addresses; ``written`` / ``read`` are the call's other
    ``(name, tensor)`` operands the kernels write / read."""
    total, _, K = q.shape
    if int(num_householder) != STEPS:
        raise ValueError(f"{NAME}: train_states holds the states of num_householder = {STEPS}; got {num_householder}")
    if train_states.dtype != torch.float32:
        raise TypeError(f"{NAME}: train_states must be torch.float32, got {train_states.dtype}")
    if train_states.device != q.device:
        raise ValueError(f"{NAME}: train_states must be on q's device ({q.device}); got {train_states.device}")
    need = train_state_slots(total, num_sequences)
    if train_states.dim() != 4 or tuple(train_states.shape[1:]) != (heads_out, VALUE_DIM, KEY_DIM) or K != KEY_DIM:
        raise ValueError(f"{NAME}: train_states must be [slots, {heads_out}, {VALUE_DIM}, {KEY_DIM}] with slots >= {need}; got {tuple(train_states.shape)}")
    if train_states.shape[0] < need:
        raise ValueError(
            f"{NAME}: train_states has {train_states.shape[0]} rows for a call that can store {need} "
            f"(gated_delta_product_train_state_slots({total}, {num_sequences}))"
        )
    if not train_states.is_contiguous():
        raise ValueError(f"{NAME}: train_states must be contiguous; got strides {tuple(train_states.stride())}")
    if train_states.data_ptr() % 16:
        raise ValueError(f"{NAME}: train_states must start at a 16-byte aligned address, got data_ptr % 16 = {train_states.data_ptr() % 16}")
    check_buffers_disjoint([("train_states", train_states), *written], read, what=f"the kernels of {NAME}")
