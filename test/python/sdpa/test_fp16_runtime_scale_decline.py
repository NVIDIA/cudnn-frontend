# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The every-plan harness counts only a plan's own non-positive runtime attn_scale refusal as a decline."""

from types import SimpleNamespace

import pytest

from sdpa.fp16 import _backend_refused_scale, _refuses_nonpositive_runtime_scale

pytestmark = pytest.mark.cpu_only_test

REFUSAL = ValueError("runtime attn_scale = -0.125: this plan needs a positive attn_scale (its kernel compiles the scale's sign); bind it as a constant")


def _cfg(scale, runtime=True):
    return SimpleNamespace(runtime_attn_scale=runtime, attn_scale_value=scale)


@pytest.mark.L0
@pytest.mark.parametrize("scale", [-0.125, 0.0])
def test_refusal_of_a_nonpositive_runtime_scale_is_a_decline(scale):
    assert _refuses_nonpositive_runtime_scale(_cfg(scale), REFUSAL)


@pytest.mark.L0
@pytest.mark.parametrize(
    "cfg, error",
    [
        (_cfg(-0.125), ValueError("attn_scale must be bound as a host FP32 scalar")),
        (_cfg(0.125), REFUSAL),
        (_cfg(-0.125, runtime=False), REFUSAL),
    ],
    ids=["malformed-binding", "positive-scale", "constant-scale"],
)
def test_other_attn_scale_errors_are_failures(cfg, error):
    assert not _refuses_nonpositive_runtime_scale(cfg, error)


def _raised_from(cause):
    try:
        raise ValueError(str(REFUSAL)) from cause
    except ValueError as e:
        return e


@pytest.mark.L0
def test_only_the_backend_execute_refusal_marks_a_backend_decline():
    backend = RuntimeError(
        "execute(handle, plan->get_raw_desc(), variant_pack_descriptor.get_ptr()) failed with message: SDPA requires a finite, positive attention scale "
        "at: x, and code: CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND"
    )
    assert _backend_refused_scale(_raised_from(backend))
    assert not _backend_refused_scale(REFUSAL)
    assert not _backend_refused_scale(_raised_from(RuntimeError("execute(...) failed with message: , and code: CUDNN_STATUS_BAD_PARAM")))
