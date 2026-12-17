# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent CPU reference for the batch-invariant collectives, and their inputs.

A reducing collective's element is ``round(((x_0 + x_1) + x_2) + ... + x_{N-1})``: rank 0's value widened to FP32, FP32
additions in group-rank order (IEEE, round to nearest even, subnormals kept), one rounding to the dtype. The copying
collectives move bytes. Shapes follow ``torch.distributed``: the leading dimension is split or concatenated in rank
order.
"""

import torch

KINDS = ("all_reduce", "reduce_scatter", "reduce", "all_gather", "all_to_all", "broadcast", "gather", "scatter")
ROOTED = ("reduce", "broadcast", "gather", "scatter")

# A value whose FP32 sum with SMALL rounds back to BIG: ((BIG + SMALL) - BIG) is 0 while (BIG - BIG) + SMALL is not, so
# a fold in any other order changes the result.
_BIG = {torch.bfloat16: 2.0**25, torch.float16: 2.0**15, torch.float32: 2.0**25}
_SMALL = {torch.bfloat16: 1.0, torch.float16: 2.0**-10, torch.float32: 1.0}


def contributions(world, shape, dtype, seed):
    """Every rank's input, on the host, the same in every process: finite values over a wide exponent range; at flat
    positions 0 to 3, negative zeros, subnormals and an order-sensitive triple."""
    generator = torch.Generator().manual_seed(seed)
    tiny = torch.finfo(dtype).smallest_normal / 4  # subnormal in the dtype and, widened, in FP32
    out = []
    for rank in range(world):
        scale = torch.exp2(torch.randint(-14, 8, shape, generator=generator).float())
        value = (torch.randn(shape, generator=generator) * scale).to(dtype)
        flat = value.view(-1)
        specials = [-0.0, tiny * (1 + rank % 3), -tiny, (_BIG[dtype], _SMALL[dtype], -_BIG[dtype])[rank] if rank < 3 else 0.0]
        for i, special in enumerate(specials[: flat.numel()]):
            flat[i] = special
        out.append(value)
    return out


def fold(rows):
    """The rank-order FP32 fold of equal-shaped contributions, rounded once to their dtype."""
    acc = rows[0].float()
    for row in rows[1:]:
        acc = acc + row.float()
    return acc.to(rows[0].dtype)


def expected(kind, xs, rank, root=0):
    """What group rank ``rank`` receives when the group's inputs are ``xs``; None where it receives nothing."""
    world = len(xs)
    if kind == "all_reduce":
        return fold(xs)
    if kind == "reduce_scatter":
        return fold(xs).chunk(world)[rank]
    if kind == "reduce":
        return fold(xs) if rank == root else None
    if kind == "all_gather":
        return torch.cat(xs)
    if kind == "all_to_all":
        return torch.cat([x.chunk(world)[rank] for x in xs])
    if kind == "broadcast":
        return xs[root]
    if kind == "gather":
        return torch.cat(xs) if rank == root else None
    if kind == "scatter":
        return xs[root].chunk(world)[rank]
    raise ValueError(kind)
