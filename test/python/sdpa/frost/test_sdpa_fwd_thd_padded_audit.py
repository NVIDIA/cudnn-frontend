# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property: every forward plan offered for a padded THD graph serves it or declines.

A THD graph always binds ragged offsets, and whether they equal prefix(lengths) is runtime data (TE's
``cu_seqlens_padded`` puts gaps between sequences, here filled with NaN). A plan that addresses sequences at the length
prefixes returns wrong rows with no error. The plans enumerated are the heuristic list plus every engine the family
offers (opt-in FROST engines included), so a leg nobody pinned by name is covered. A plan passes if its live O/Stats rows
match the reference or if building it raises a typed decline; anything else (wrong rows, an untyped error) fails.
"""

import os

import pytest
import torch

import cudnn
from frost_test_utils import requires_dsl
import test_sdpa_fwd_thd_sm90_offsets as padded

pytestmark = [pytest.mark.L1, requires_dsl]

_PADS = {"q": [5, 0, 9], "o": [5, 0, 9], "k": [3, 11, 0], "v": [3, 11, 0]}
_LENS = {
    "prefill": ([130, 64, 7], [130, 200, 7]),
    "decode": ([1, 1, 1], [130, 200, 7]),
    "short_q": ([3, 2, 1], [130, 200, 7]),
}
_DECLINES = (NotImplementedError, cudnn.cudnnGraphNotSupportedError)


_KNOB_GRID = [
    {},
    *(
        {cudnn.knob_type.TILE_CGA_M: cga, cudnn.knob_type.SPLIT_KV: split, cudnn.knob_type.PACK_GQA: pack}
        for cga in (1, 2)
        for split in (1, 3)
        for pack in (0, 1)
    ),
]


_MAX_PLANS = 4000


def _select(index, consulted):
    """Plan ``index``: the heuristic list first, then every offered engine under each knob combination.

    ``consulted`` is set once the build reaches plan selection; a graph no engine proposes a plan for fails before it."""

    def select(graph, _name):
        consulted.append(index)
        count = graph.get_execution_plan_count()
        if index < count:
            graph.select_plan(index)
            return
        from cudnn.engines.manifest import family_for

        offered = list(family_for(graph).offered_ids(graph).items())
        extra = index - count
        if extra >= len(offered) * len(_KNOB_GRID):
            raise IndexError
        graph.create_execution_plan(offered[extra // len(_KNOB_GRID)][1], _KNOB_GRID[extra % len(_KNOB_GRID)])
        graph.select_plan(graph.get_execution_plan_count() - 1)

    return select


def _live_bytes(stor, geom, lens_q):
    starts = geom["o"][0]
    return torch.cat([stor["o"][starts[i] : starts[i] + n].reshape(-1).view(torch.int16) for i, n in enumerate(lens_q) if n])


def _enumerate_and_run(monkeypatch, lens, mask, d, h, hkv, dtype, stats, sink=False, runtime_scale=False):
    lens_q, lens_kv = lens
    monkeypatch.setattr(padded, "_D", d)
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    served, declined, wrong = [], [], []
    index = 0
    while True:
        assert index < _MAX_PLANS, f"plan enumeration did not terminate after {_MAX_PLANS} plans"
        consulted = []
        monkeypatch.setattr(padded, "_select_engine", _select(index, consulted))
        if os.environ.get("PADDED_AUDIT_TRACE"):
            print(f"TRACE plan {index} free={torch.cuda.mem_get_info()[0] >> 20}MiB", flush=True)
        try:
            packed, stor, geom, hh = padded._run_padded_full(
                lens_q, lens_kv, _PADS, h_q=h, h_kv=hkv, dtype=dtype, gap="nan", stats=stats, mask=mask, handles=True, sink=sink, runtime_scale=runtime_scale
            )
        except IndexError:
            break
        except _DECLINES as e:
            declined.append((index, f"{type(e).__name__}: {str(e)[:90]}"))
            if not consulted:
                break  # the build declined before plan selection: no engine offers this graph, nothing to enumerate
            if os.environ.get("PADDED_AUDIT_TRACE") and index < 8:
                print(f"TRACE decline {index}: {declined[-1][1]}", flush=True)
        except AssertionError as e:
            wrong.append((index, str(e)[:120]))
        except Exception as e:  # noqa: BLE001  an untyped failure is reported, not silently skipped
            wrong.append((index, f"untyped {type(e).__name__}: {str(e)[:120]}"))
        else:
            try:
                name = hh.g.get_plan_name_at_index(hh.g._plan_index)
            except Exception:  # noqa: BLE001
                name = f"plan{index}"
            try:
                if sink:
                    # No sink reference: the same plan on the packed layout (no gaps) must give the same live bytes.
                    _, stor0, geom0, _ = padded._run_padded_full(
                        lens_q,
                        lens_kv,
                        {p: [0] * len(lens_q) for p in _PADS},
                        h_q=h,
                        h_kv=hkv,
                        dtype=dtype,
                        gap="nan",
                        stats=stats,
                        mask=mask,
                        handles=True,
                        sink=True,
                        runtime_scale=runtime_scale,
                    )
                    assert torch.equal(_live_bytes(stor, geom, lens_q), _live_bytes(stor0, geom0, lens_q)), "padded live rows differ from the packed run"
                else:
                    padded._check(lens_q, lens_kv, packed, stor, geom, mask, stats=stats)
                served.append(name)
            except AssertionError as e:
                wrong.append((name, str(e)[:120]))
        index += 1
    return served, declined, wrong


@pytest.mark.parametrize("lens_kind", list(_LENS))
@pytest.mark.parametrize("mask", ["none", "causal", "swa_br"])
@pytest.mark.parametrize("d", [64, 128, 192, 256, 512])
@pytest.mark.parametrize("h,hkv", [(8, 4), (4, 4)], ids=["gqa", "mha"])
@pytest.mark.parametrize("stats", [None, "token_major"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("sink", [False, True], ids=["nosink", "sink"])
def test_every_offered_plan_serves_padded_thd_or_declines(monkeypatch, lens_kind, mask, d, h, hkv, stats, dtype, sink):
    served, declined, wrong = _enumerate_and_run(monkeypatch, _LENS[lens_kind], mask, d, h, hkv, dtype, stats, sink)
    if os.environ.get("PADDED_AUDIT_PRINT"):
        print(
            f"AUDIT {lens_kind} {mask} d{d} h{h}/{hkv} {stats} {dtype}: served={sorted({s.split('[')[0] for s in served})} declined={len(declined)} wrong={wrong}"
        )
    assert not wrong, f"plans that mis-serve a padded THD layout: {wrong}"


@pytest.mark.L0
@pytest.mark.parametrize("d", [64, 192], ids=["d64", "d192"])
def test_runtime_attn_scale_padded_thd(monkeypatch, d):
    """TE's padded THD forward graph (runtime attn_scale) is served right or declined by every offered plan."""
    _, _, wrong = _enumerate_and_run(monkeypatch, _LENS["prefill"], "causal", d, 8, 2, torch.bfloat16, None, runtime_scale=True)
    assert not wrong, f"plans that mis-serve a padded THD layout: {wrong}"
