# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM80 bias forward O/Stats repeatability and batch isolation (engines 20546 / 20547 / 20548); backward is unsupported.

Fixed plans are compared within one GPU/compiler/runtime. No cross-runtime byte identity
is claimed. The query and key tails are partial tiles, the bias row pitch is wider than
S_kv, and row 0 is empty.
"""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays, assert_golden, snapshot
from frost_test_utils import _SM, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM not in (80, 86, 89), reason="requires a part the SM80 rows serve")]

# (head dim, causal, bias batch/head extents, kernel body)
_CELLS = {
    "d128-dense": (128, False, "BH", "f16_k_prefetch"),
    "d128-causal": (128, True, "B1", "f16_k_prefetch"),
    "d256-causal": (256, True, "BH", "d256_kv_prefetch"),
    "d512-causal": (512, True, "1H", "wide_cooperative"),
}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("bias_fp32", [False, True], ids=["io-bias", "fp32-bias"])
@pytest.mark.parametrize("cell", list(_CELLS))
def test_sm80_bias_forward_determinism(dtype, bias_fp32, cell):
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm80
    from cutlass.base_dsl.version_info import CUDA_VERSION

    d, causal, form, body = _CELLS[cell]
    b, h, hk, sq, sk, pitch = 3, 64, 16, 129, 257, 272
    # CPU seeding preserves inputs independently of the GPU's SM count.
    gen = torch.Generator().manual_seed(2193)
    bias_shape = (b if form[0] == "B" else 1, h if form[1] == "H" else 1, sq, pitch)
    base = {
        "q": (torch.randn(b, h, sq, d, generator=gen) * 0.2).to(dtype).cuda(),
        "k": (torch.randn(b, hk, sk, d, generator=gen) * 0.2).to(dtype).cuda(),
        "v": (torch.randn(b, hk, sk, d, generator=gen) * 0.2).to(dtype).cuda(),
        "bias": (torch.randn(*bias_shape, generator=gen) * 0.7).to(torch.float32 if bias_fp32 else dtype).cuda(),
    }
    # Include an empty logical row and a non-tile-aligned key tail.
    base["bias"][:, :, 0, :sk] = -torch.inf
    per_batch = bias_shape[0] > 1

    def build(order, *, changed_neighbors=False):
        index = torch.tensor(order, dtype=torch.int64, device="cuda")
        tensors = {name: value.index_select(0, index) if (name != "bias" or per_batch) else value.clone() for name, value in base.items()}
        if changed_neighbors:
            for i, source in enumerate(order):
                if source != 0:
                    for name in ("q", "k", "v"):
                        tensors[name][i].mul_(-0.5)
                    if per_batch:
                        tensors["bias"][i].mul_(0.5)
        tensors["bias"] = tensors["bias"][..., :sk]
        tensors["o"] = torch.empty_like(tensors["q"])
        tensors["lse"] = torch.empty(len(order), h, sq, dtype=torch.float32, device="cuda")
        api = SdpaFwdDslSm80(
            tensors["q"],
            tensors["k"],
            tensors["v"],
            tensors["o"],
            sample_lse=tensors["lse"],
            sample_bias=tensors["bias"],
            scale_softmax=d**-0.5,
            is_causal=causal,
        )
        api.check_support()
        api.compile()
        assert api._params.has_bias and api._sm80_spec.operands[8].shape == tuple(tensors["bias"].shape)
        assert api._k_mod.__file__.replace("\\", "/").endswith(f"/sm80/{body}/kernel.py")

        def run():
            tensors["o"].fill_(torch.nan)
            tensors["lse"].fill_(torch.nan)
            api.execute(tensors["q"], tensors["k"], tensors["v"], tensors["o"], tensors["lse"], bias_tensor=tensors["bias"])
            return {name: tensors[name] for name in ("o", "lse")}

        return run, tensors

    run, tensors = build([0, 1, 2])
    original = assert_replays(run, repeats=4)
    # Independent FP64 reference, distinct from the bytewise comparisons.
    q, k, v = (tensors[name].double() for name in ("q", "k", "v"))
    scores = (q @ k.repeat_interleave(h // hk, 1).transpose(-1, -2)) * d**-0.5 + tensors["bias"].double()
    if causal:
        # Top-left alignment on S_q = 129, S_kv = 257.
        scores.masked_fill_(torch.arange(sk, device="cuda")[None, :] > torch.arange(sq, device="cuda")[:, None], -torch.inf)
    reference = scores.softmax(-1).nan_to_num() @ v.repeat_interleave(h // hk, 1)
    torch.testing.assert_close(original["o"].double(), reference, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(original["lse"].double(), scores.logsumexp(-1), atol=3e-4, rtol=3e-4)
    want = {name: value[:1] for name, value in original.items()}
    for order, changed in [([0], False), ([2, 0, 1], False), ([0, 0, 2, 1], True)]:
        fresh, fresh_tensors = build(order, changed_neighbors=changed)
        actual = assert_replays(fresh, repeats=3)
        for i, source in enumerate(order):
            if source == 0:
                assert_bitwise({name: value[i : i + 1] for name, value in actual.items()}, want, f"batch {order}, changed={changed}, index={i}")
        captured = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(captured, stream=stream):
            fresh()
        torch.cuda.current_stream().wait_stream(stream)
        captured.replay()
        assert_bitwise(snapshot({name: fresh_tensors[name] for name in ("o", "lse")}), actual, "captured replay")
        captured.reset()

    assert_golden(
        f"sdpa_sm80_bias_fwd_{str(dtype).split('.')[-1]}_{'fp32' if bias_fp32 else 'io'}_{cell.replace('-', '_')}_cuda{CUDA_VERSION.major}{CUDA_VERSION.minor}",
        {name: tensors[name] for name in ("q", "k", "v", "bias")},
        original,
    )
