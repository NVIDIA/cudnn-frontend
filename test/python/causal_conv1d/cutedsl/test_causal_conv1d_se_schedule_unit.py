# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed backward schedule properties: kernel contracts, workspace and grid bounds.

Split counts and admission boundaries are measured and may change with tuning;
these tests check what every schedule must satisfy instead of pinning a table.
"""

import functools
import importlib.util
from itertools import product
from pathlib import Path
import pytest

pytestmark = pytest.mark.L0

PERSISTENT_CAPABILITIES = ((10, 0), (10, 3), (10, 7))
TOKENS = (0, 1, 63, 64, 65, 4095, 4096, 5155, 8191, 8192, 131072, 2**31 - 257, 2**31 - 256, 2**31)
CHANNELS = (8, 24, 256, 768, 1032, 2048, 4096)
STREAM_SMS = (1, 2, 24, 108, 148, 216)
# Bound on the [splits, width + 1, channels] parameter-partial workspace.
PARTIAL_WORKSPACE_BYTES = 16 * 1024 * 1024


@functools.cache
def _module():
    path = Path(__file__).resolve().parents[4] / "python/cudnn/causal_conv1d_se/schedule.py"
    spec = importlib.util.spec_from_file_location("se_schedule_unit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _schedule(*args):
    return _module().backward_schedule(*args)


def _qualified(capability, width, dtype, silu, native):
    return capability in PERSISTENT_CAPABILITIES and width == 4 and dtype == "torch.bfloat16" and silu and native


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (10, 3), (10, 7), (12, 0)])
@pytest.mark.parametrize("width", [2, 4, 8])
@pytest.mark.parametrize("dtype", ["torch.bfloat16", "torch.float16", "torch.float32"])
@pytest.mark.parametrize("silu,native", [(True, True), (True, False), (False, True)])
def test_every_plan_fits_its_kernel_and_workspace(capability, width, dtype, silu, native):
    partial_bytes = 8 if dtype == "torch.float32" else 4
    for tokens, channels, sms in product(TOKENS, CHANNELS, STREAM_SMS):
        case = (tokens, channels, sms)
        route, splits = _schedule(tokens, channels, width, dtype, silu, native, capability, sms)
        assert route in ("tiled", "persistent"), case
        assert type(splits) is int and splits >= 1, case
        if route == "persistent":
            # launch_supported_backward: BF16 width-four SiLU without history, whole 256-channel TMA tiles, int32 tokens.
            assert _qualified(capability, width, dtype, silu, native), case
            assert channels % 256 == 0 and 0 < tokens < 2**31, case
            # At most two CTAs per SM of the launch stream, or one split when it has fewer SMs than channel tiles.
            channel_tiles = channels // 256
            assert channel_tiles * splits <= max(2 * sms, channel_tiles), case
        else:
            assert splits == 1 or splits * (width + 1) * channels * partial_bytes <= PARTIAL_WORKSPACE_BYTES, case
            if _qualified(capability, width, dtype, silu, native):
                # A split past the last 64-token tile would only write zero partials.
                assert splits <= max(1, -(-tokens // 64)), case


@pytest.mark.parametrize("capability", PERSISTENT_CAPABILITIES)
def test_persistent_splits_grow_with_the_stream_sm_count(capability):
    reached = False
    for tokens, channels in product(TOKENS, CHANNELS):
        plans = [_schedule(tokens, channels, 4, "torch.bfloat16", True, True, capability, sms) for sms in STREAM_SMS]
        persistent = [splits for route, splits in plans if route == "persistent"]
        if len(persistent) == len(plans):
            reached = True
            assert persistent == sorted(persistent), (tokens, channels, persistent)
            assert persistent[0] < persistent[-1], (tokens, channels, persistent)
    assert reached, f"no qualified shape selects the persistent backward on {capability}"


@pytest.mark.parametrize(
    "width,dtype,silu,native,capability",
    [
        (3, "torch.bfloat16", True, True, (10, 3)),
        (4, "torch.float32", True, True, (10, 3)),
        (4, "torch.float16", True, True, (10, 3)),
        (4, "torch.bfloat16", False, True, (10, 3)),
        (4, "torch.bfloat16", True, False, (10, 3)),
        (4, "torch.bfloat16", True, True, (9, 0)),
    ],
)
def test_preserve_unqualified_fallbacks(width, dtype, silu, native, capability):
    assert _schedule(131072, 2048, width, dtype, silu, native, capability, 148)[0] == "tiled"
