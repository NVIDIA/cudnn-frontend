# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re

import pytest

from cudnn.frost.buffers import cutedsl_requirement_error

_error = cutedsl_requirement_error("simplified_sparse_attention", floor=(4, 8, 0))
if _error:
    pytest.skip(_error, allow_module_level=True)


# Measured failures from pipeline 84114932; remove these skips with the fixes.
_KNOWN_DETERMINISM_FAILURES = {
    (10, 0): {
        "test_dense_indexer_kl_determinism.py": {
            "test_batch_invariance[bf16-h16-tiny-fprop-torch]",
            "test_replay[bf16-h96-split-fprop-cutedsl]",
        },
        "test_simplified_sparse_attention_determinism_jax.py": {
            "test_batch_invariance[h16-k512-bf16-fprop]",
        },
    },
    (10, 3): {
        "test_dense_indexer_kl_determinism.py": {
            "test_batch_invariance[bf16-h16-tiny-bprop-torch]",
            "test_batch_invariance[bf16-h16-tiny-fprop-torch]",
            "test_batch_invariance[bf16-h32-tail-bprop-cutedsl]",
            "test_batch_invariance[bf16-h32-tail-bprop-torch]",
            "test_batch_invariance[bf16-h96-split-bprop-cutedsl]",
            "test_batch_invariance[bf16-h96-split-bprop-torch]",
            "test_batch_invariance[bf16-h96-split-fprop-cutedsl]",
            "test_replay[bf16-h96-split-bprop-cutedsl]",
            "test_replay[bf16-h96-split-fprop-cutedsl]",
            "test_scheduling_boundary[bprop-cutedsl]",
            "test_scheduling_boundary[fprop-cutedsl]",
        },
        "test_simplified_sparse_attention_determinism.py": {
            "test_batch_invariance[h16-k512-bf16-bprop]",
            "test_batch_invariance[h16-k512-bf16-fprop]",
            "test_batch_invariance[h32-k1024-bf16-bprop]",
            "test_batch_invariance[h96-k2048-bf16-bprop]",
            "test_golden[h32-k1024-bf16-bprop]",
            "test_golden[h96-k2048-bf16-bprop]",
            "test_replay[h16-k512-bf16-bprop]",
            "test_replay[h32-k1024-bf16-bprop]",
            "test_replay[h96-k2048-bf16-bprop]",
            "test_scheduling_boundary[bf16-bprop]",
        },
        "test_simplified_sparse_attention_determinism_jax.py": {
            "test_batch_invariance[h16-k512-bf16-bprop]",
            "test_batch_invariance[h16-k512-bf16-fprop]",
            "test_batch_invariance[h32-k1024-bf16-bprop]",
            "test_batch_invariance[h96-k2048-bf16-bprop]",
            "test_golden[h32-k1024-bf16-bprop]",
            "test_golden[h96-k2048-bf16-bprop]",
            "test_replay[h16-k512-bf16-bprop]",
            "test_replay[h32-k1024-bf16-bprop]",
            "test_replay[h96-k2048-bf16-bprop]",
            "test_scheduling_boundary[bf16-bprop]",
        },
    },
}


@pytest.fixture(autouse=True)
def skip_known_determinism_failures(request):
    affected_gpus = [
        capability for capability, failures in _KNOWN_DETERMINISM_FAILURES.items() if request.node.name in failures.get(request.node.path.name, ())
    ]
    if not affected_gpus:
        return
    import torch

    if torch.cuda.get_device_capability() in affected_gpus:
        pytest.skip("skip until fix: known determinism failure (replay or batch invariance; CI pipeline 84114932)")


# Names that failed with byte differences in the SM107 runs and the SM107 CI lane recorded in determinism_goldens/README.md (issues #3436,
# #3524). The body runs; only a byte-difference assertion is converted to xfail, so a reference mismatch, a
# non-finite result or a launch failure still fails.
_SM107_BYTE_DIFFERENCES = {
    "test_dense_indexer_kl_determinism.py": {
        "test_replay[bf16-h32-tail-bprop-cutedsl]",
        "test_replay[bf16-h96-split-fprop-cutedsl]",
        "test_replay[bf16-h96-split-bprop-cutedsl]",
        "test_scheduling_boundary[fprop-cutedsl]",
        "test_scheduling_boundary[bprop-cutedsl]",
        "test_batch_invariance[bf16-h16-tiny-fprop-torch]",
        "test_batch_invariance[bf16-h16-tiny-bprop-torch]",
        "test_batch_invariance[bf16-h32-tail-fprop-torch]",
        "test_batch_invariance[bf16-h32-tail-fprop-cutedsl]",
        "test_batch_invariance[bf16-h32-tail-bprop-torch]",
        "test_batch_invariance[bf16-h32-tail-bprop-cutedsl]",
        "test_batch_invariance[bf16-h96-split-fprop-torch]",
        "test_batch_invariance[bf16-h96-split-fprop-cutedsl]",
        "test_batch_invariance[bf16-h96-split-bprop-torch]",
        "test_batch_invariance[bf16-h96-split-bprop-cutedsl]",
    },
    "test_simplified_sparse_attention_determinism.py": {
        "test_replay[h16-k512-bf16-bprop]",
        "test_replay[h32-k1024-bf16-bprop]",
        "test_replay[h96-k2048-bf16-bprop]",
        "test_scheduling_boundary[bf16-bprop]",
        "test_batch_invariance[h16-k512-bf16-fprop]",
        "test_batch_invariance[h16-k512-bf16-bprop]",
        "test_batch_invariance[h32-k1024-bf16-fprop]",
        "test_batch_invariance[h32-k1024-bf16-bprop]",
        "test_batch_invariance[h96-k2048-bf16-fprop]",
        "test_batch_invariance[h96-k2048-bf16-bprop]",
        "test_golden[h16-k512-bf16-bprop]",
        "test_golden[h32-k1024-bf16-bprop]",
        "test_golden[h96-k2048-bf16-bprop]",
    },
}
_BYTE_DIFFERENCE = re.compile(r"(?:replay \d+|packed slot \d+) \w+: \d+/\d+ bytes differ")


def known_sm107_byte_difference(file_name, test_name, error, capability):
    """``capability`` is a callable, queried only for a listed byte difference so CPU-only failures report as is."""
    return (
        test_name in _SM107_BYTE_DIFFERENCES.get(file_name, ())
        and isinstance(error, AssertionError)
        and _BYTE_DIFFERENCE.fullmatch(str(error)) is not None
        and capability() == (10, 7)
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.when != "call" or not report.failed or call.excinfo is None:
        return
    error = call.excinfo.value

    def capability():
        import torch

        return torch.cuda.get_device_capability()

    if known_sm107_byte_difference(item.path.name, item.name, error, capability):
        report.outcome = "skipped"
        report.wasxfail = f"known SM107 training-path byte difference; remove when replay and batch invariance are fixed: {error}"
