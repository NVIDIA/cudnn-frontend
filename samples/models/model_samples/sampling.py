# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Token choice on the GPU.

Greedy only for now: the id of the largest logit of every sequence, int32, without a host read.  Among exactly equal largest
logits the choice is PyTorch's; the tie-out counts such a step as a near-tie.  Sampling with temperature, top-k and top-p arrives
as one option with the stack that needs it.

A run that forces its count of new tokens keeps the end tokens out of the choice (``kept_out``, ``without``): the logits a
choice reads then hold ``-inf`` where an end token stands, so the choice is the largest logit of every other id and no end
token is among the forced tokens.  It is the stop rule of such a run and nothing else: no other id is ever kept out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch


@dataclass(frozen=True)
class Sampling:
    kind: str = "greedy"


GREEDY = Sampling()


def greedy(logits: torch.Tensor) -> torch.Tensor:
    """``[rows, vocabulary]`` logits -> ``[rows]`` int32 ids of the largest logit."""
    return torch.argmax(logits, dim=-1).to(torch.int32)


def kept_out(ids: Sequence[int], width: int, device, listed: Optional[torch.Tensor] = None) -> Optional[tuple]:
    """What :func:`without` reads beside the logits of a token choice that never takes one of ``ids`` (the end tokens of a
    run that forces its count of new tokens): ``(mask, floor)`` -- ``[width]`` bool on ``device``, true in the columns that
    stand for those ids, and the 0-dim bf16 ``-inf`` such a column is read as.  Column ``c`` stands for the id ``c``; with
    ``listed`` (``[width]`` ids, the rows a head is cut to) for the id ``listed[c]``.  ``None`` where no column stands for
    one of the ids: that choice reads its logits as they are, with no launch more.  Made once with a load, outside every
    recording: a recorded step then forms the logits it chooses from in one launch, from tensors alone."""
    out = sorted({int(i) for i in ids})
    if listed is None:
        mask = torch.zeros(int(width), dtype=torch.bool)
        mask[[i for i in out if 0 <= i < int(width)]] = True
    else:
        if listed.dim() != 1 or int(listed.numel()) != int(width):
            raise ValueError(f"the listed ids of a head cut to {int(width)} rows are one id per row; got {list(listed.shape)}")
        mask = torch.isin(listed.detach().to("cpu", torch.int64), torch.tensor(out, dtype=torch.int64))
    if not bool(mask.any()):
        return None
    return mask.to(device), torch.full((), float("-inf"), dtype=torch.bfloat16, device=device)


def without(logits: torch.Tensor, out: Optional[tuple]) -> torch.Tensor:
    """``logits`` ``[rows, width]`` as a token choice reads them that never takes a kept-out id (``out``: :func:`kept_out`):
    a tensor of its own with ``-inf`` in the columns of those ids and every other element as it is -- one launch, a
    select, no arithmetic on a value.  ``logits`` itself is not written: what a step hands back and records are the
    head's logits.  ``out=None``: ``logits`` itself, and nothing is launched."""
    if out is None:
        return logits
    mask, floor = out
    return torch.where(mask, floor, logits)


def margin(logits: torch.Tensor) -> torch.Tensor:
    """The gap between the largest and the second largest logit of every row, in fp32."""
    top = torch.topk(logits.float(), 2, dim=-1).values
    return top[..., 0] - top[..., 1]


def accepted(windows: Sequence, greedy: Sequence) -> int:
    """How many drafted tokens a verify step keeps, by the greedy rule, from what its host read gave: ``windows`` the ids the
    step was fed and ``greedy`` the greedy id after each of them, as ``[sequences][tokens]`` lists (``[tokens]`` lists for
    one sequence).  Token 0 of a window is the token the run kept last; the tokens behind it are drafted.  A drafted token
    is kept while it equals the greedy token of the position in front of it, so a sequence keeps its leading drafted
    tokens with ``window[t + 1] == greedy[t]``.

    Returns the SMALLEST such count of the set: a step keeps one count for all its sequences (``Session.accept``), and only
    the smallest keeps nothing a sequence did not accept.  ``ValueError`` for lists of two shapes."""
    if windows and not isinstance(windows[0], (list, tuple)):
        windows, greedy = [windows], [greedy]
    if (
        len(windows) != len(greedy)
        or not windows
        or any(len(window) != len(chosen) or len(window) != len(windows[0]) for window, chosen in zip(windows, greedy))
    ):
        raise ValueError("the windows a verify step was fed and its greedy ids are lists of one shape, [sequences][tokens]; got two shapes")
    counts = []
    for window, chosen in zip(windows, greedy):
        kept = 0
        while kept + 1 < len(window) and int(window[kept + 1]) == int(chosen[kept]):
            kept += 1
        counts.append(kept)
    return min(counts)


def kept_constants(tokens: int, device) -> tuple:
    """What :func:`kept_on_device` reads beside a step's ids, for steps of ``tokens`` tokens per sequence: ``(index, limit)``
    -- ``[tokens - 1]`` int64, the count a sequence keeps where its drafted token ``t + 1`` is the first that differs, and
    the 0-dim int64 ``tokens - 1``, the count where none does.  Made once with a state, outside every recording: a
    recorded step then forms its count from tensors alone."""
    return torch.arange(tokens - 1, dtype=torch.int64, device=device), torch.full((), tokens - 1, dtype=torch.int64, device=device)


def kept_on_device(window: torch.Tensor, greedy: torch.Tensor, sequences: int, constants: tuple) -> torch.Tensor:
    """The count :func:`accepted` returns from a host read, formed on the device without one -> a 0-dim int64 tensor.
    ``window`` and ``greedy`` are the rows of one verify step, ``[sequences x tokens]`` int32 each, sequence by sequence;
    ``constants`` is :func:`kept_constants` of the step's tokens.  The same rule: a sequence keeps its leading drafted
    tokens with ``window[t + 1] == greedy[t]``, the step the smallest count of its sequences.  Four launches, no host
    integer: what a recorded verify step moves its own position rows by."""
    index, limit = constants
    match = window.view(sequences, -1)[:, 1:] == greedy.view(sequences, -1)[:, :-1]
    return torch.where(match, limit, index).amin(dim=1).amin()
