# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

from cudnn.sdpa.fwd.kernels.sm80.tile_bounds import ceil_div

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]

_I32_MIN, _I32_MAX = -(2**31), 2**31 - 1


class _I32:
    """Host model of the kernel's Int32 scalars: two's-complement wrap on every op, floor or truncating division."""

    def __init__(self, value, trunc):
        self.value = (value - _I32_MIN) % 2**32 + _I32_MIN
        self.trunc = trunc

    @staticmethod
    def _raw(other):
        return other.value if isinstance(other, _I32) else int(other)

    def __add__(self, other):
        return _I32(self.value + self._raw(other), self.trunc)

    def __mul__(self, other):
        return _I32(self.value * self._raw(other), self.trunc)

    def __floordiv__(self, other):
        d = self._raw(other)
        q = abs(self.value) // abs(d) * (1 if (self.value >= 0) == (d > 0) else -1) if self.trunc else self.value // d
        return _I32(q, self.trunc)

    def __lt__(self, other):
        return self.value < self._raw(other)


@pytest.mark.parametrize("trunc", [False, True], ids=["floor", "trunc"])
@pytest.mark.parametrize("tile", [32, 64, 128])
def test_ceil_div_is_exact_up_to_the_int32_limit(tile, trunc):
    near_max = range(_I32_MAX - 2 * tile, _I32_MAX + 1)
    near_zero = range(-2 * tile, 2 * tile + 1)
    for x in [*near_max, *near_zero, _I32_MIN + tile]:
        got = ceil_div(_I32(x, trunc), tile)
        assert got.value == -(-x // tile), (x, tile)


def test_live_kv_at_the_int32_limit_keeps_its_tiles():
    for trunc in (False, True):
        assert ceil_div(_I32(_I32_MAX - 47, trunc), 64).value == 2**25
