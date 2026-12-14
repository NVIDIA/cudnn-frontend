# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The DSA score recompute plan runs its SM100 tcgen05 kernel on every non-SM90 part, so its gate declines cc 12.x as well
as pre-SM90 parts.

cc 12.x reports a major above 10, so the former ``major != 9 and major < 10`` gate admitted it: check_support() returned True and
the tcgen05 kernel then failed to build for ``sm_120a``. Likewise cc 11.0 passes ``has_tcgen05`` but has no entry in the
DSA compiler target map, so the score recompute, IndexerForward and IndexerTopK gates ask that map too. The indexer backward gate (an explicit SM90 / SM100-family capability
set) is covered by ``test_DSA_indexer_backward_check_support_envelope``."""

import pytest
import torch

pytestmark = pytest.mark.L0


def _report_cc(monkeypatch, cc):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: cc)


_GATE = "requires SM90 or SM100"
_NO_TARGET = "Unsupported GPU compute capability"


@pytest.mark.parametrize(
    "cc,declined",
    [((8, 0), _GATE), ((9, 0), None), ((10, 0), None), ((10, 3), None), ((11, 0), _NO_TARGET), ((12, 0), _GATE), ((12, 1), _GATE)],
)
def test_score_recompute_capability_gate(monkeypatch, cc, declined):
    try:
        from cudnn.deepseek_sparse_attention.score_recompute import api
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")
    from cudnn.api_base import APIBase

    class _Plan(APIBase):
        def check_support(self):
            return True

        def compile(self):
            pass

        def execute(self, *args, **kwargs):
            pass

    _report_cc(monkeypatch, cc)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    if declined:
        with pytest.raises(RuntimeError, match=declined):
            api._check_score_arch(_Plan())
    else:
        api._check_score_arch(_Plan())


def test_indexer_forward_declines_a_capability_without_a_compiler_target(monkeypatch):
    try:
        from cudnn import DSA
        from cudnn.deepseek_sparse_attention.indexer_forward import api
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to build IndexerForward tensor descriptors")

    b, s_q, s_k, h_q, d = 1, 64, 256, 64, 128
    q = torch.empty(b, s_q, h_q, d, dtype=torch.bfloat16, device="cuda")
    k = torch.empty(b, s_k, 1, d, dtype=torch.bfloat16, device="cuda")
    w = torch.empty(b, s_q, h_q, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(b, s_q, s_k, dtype=torch.float32, device="cuda")
    monkeypatch.setattr(api, "device_major", lambda: 11)
    _report_cc(monkeypatch, (11, 0))
    with pytest.raises(RuntimeError, match=_NO_TARGET):
        DSA.IndexerForward(q, k, w, out, ratio=4).check_support()


def test_indexer_top_k_declines_a_capability_without_a_compiler_target(monkeypatch):
    try:
        from cudnn import DSA
        from cudnn.deepseek_sparse_attention.indexer_top_k import api
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to build IndexerTopK tensor descriptors")

    input_values = torch.empty(64, 4096, dtype=torch.float32, device="cuda")
    seq_lens = torch.full((64,), 4096, dtype=torch.int32, device="cuda")
    monkeypatch.setattr(api, "device_capability", lambda device=None: (11, 0))
    _report_cc(monkeypatch, (11, 0))
    with pytest.raises(RuntimeError, match=_NO_TARGET):
        DSA.IndexerTopK(sample_input_values=input_values, sample_seq_lens=seq_lens, top_k=512).check_support()
