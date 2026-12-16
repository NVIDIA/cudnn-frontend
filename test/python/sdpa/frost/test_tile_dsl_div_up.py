# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``tile_dsl.mask._div_up`` (KV tile and page counts of the forward kernels) compiled into a probe kernel: exact
ceil(a / b) for Int32 inputs of either sign, up to INT32_MAX, where ``a + b - 1`` would leave Int32."""

import pytest
import torch

from frost_test_utils import _dsl_installed, requires_dsl, requires_sm80

pytestmark = [pytest.mark.L0, requires_dsl, requires_sm80]

_INT32_MAX = 2**31 - 1
_INPUTS = [-(2**31) + 4096, -257, -256, -129, -1, 0, 1, 127, 128, 129, 255, 256, 9000] + [_INT32_MAX - k for k in range(0, 300, 7)]

if _dsl_installed():
    import cuda.bindings.driver as _cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from cudnn.frost.tile_dsl.mask import _div_up

    @cute.kernel
    def _probe_kernel(in_t: cute.Tensor, out_t: cute.Tensor, n: cutlass.Int32, b: cutlass.Constexpr[int]):
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < n:
            out_t[tidx] = _div_up(cutlass.Int32(in_t[tidx]), b)

    _probe_kernel.set_name_prefix("cudnn")

    @cute.jit
    def _probe_host(in_t, out_t, n, b: cutlass.Constexpr[int], stream):
        _probe_kernel(in_t, out_t, n, b).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)


@pytest.mark.parametrize("b", [16, 32, 48, 64, 128, 256])
def test_div_up_exact_to_int32_max(b):
    assert len(_INPUTS) <= 128
    dev = torch.device("cuda")
    inp = torch.tensor(_INPUTS, dtype=torch.int32, device=dev)
    out = torch.full_like(inp, -7)
    stream = _cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (from_dlpack(inp, assumed_align=16), from_dlpack(out, assumed_align=16), cutlass.Int32(len(_INPUTS)), b, stream)
    cute.compile(_probe_host, *args)(args[0], args[1], args[2], stream)
    torch.cuda.synchronize()
    assert out.cpu().tolist() == [-(-a // b) for a in _INPUTS]
