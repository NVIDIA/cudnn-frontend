# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 per-tensor FP8 decode identity: D128 E4M3 / E5M2 Q/K/V, dense Q with at most 128 query rows per KV head, dense or
paged K/V, split-KV, causal with an optional sliding window."""

from dataclasses import dataclass, replace

from cudnn import data_type
from cudnn.frost.tile_dsl.constants import SCHED_NATURAL

NAME = "sdpa_fwd_sm90_decode_fp8"
TEMPLATE_NAME = "decode_fp8"
KERNEL_FILE = "sm90/decode_fp8/kernel.py"
LEGACY_ROW = "sdpa_fwd_prefill_sm90"
# The MMA N axis of one CTA: a chunk of the KV head's query rows (H_q / H_kv heads x S_q tokens).
MAX_ROWS = 64
# A KV head's query rows: more than MAX_ROWS split into equal chunks, one CTA each, each re-reading the head's K/V.
MAX_QUERY_ROWS = 2 * MAX_ROWS
KV_TILE = 128
# CUDA's grid y and z limit: the launch is (split, H_kv x row chunks, batch).
MAX_GRID_YZ = 65535


def page_served(page_size: int) -> bool:
    """Dense K/V (0), a page that divides the 128-key tile (at least the 8-row swizzle atom), or whole tiles per page."""
    return page_size == 0 or (8 <= page_size <= 128 and 128 % page_size == 0) or (page_size > 128 and page_size % 128 == 0)


def query_rows(facts) -> int:
    return (facts.h_q // facts.h_kv) * facts.s_q


def row_chunks(h_q: int, h_kv: int, s_q: int) -> tuple[int, int]:
    """(chunks, N): the KV head's query rows in the fewest chunks of at most MAX_ROWS, each padded to whole 8-row groups. The
    launch is one CTA per (split, KV head x chunk, batch)."""
    rows = (h_q // h_kv) * s_q
    chunks = -(-rows // MAX_ROWS)
    return chunks, -(-(-(-rows // chunks)) // 8) * 8


def grid_mismatch(b: int, h_q: int, h_kv: int, s_q: int):
    """Why the launch grid does not fit, or None; call it once the query rows fit MAX_QUERY_ROWS."""
    chunks, _ = row_chunks(h_q, h_kv, s_q)
    if h_kv * chunks > MAX_GRID_YZ or b > MAX_GRID_YZ:
        return f"{NAME} launches H_kv x row chunks ({h_kv} x {chunks}) and the batch ({b}) on grid y and z, at most {MAX_GRID_YZ} each"
    return None


def in_domain(facts):
    return (
        facts.device_cc == (9, 0)
        and (facts.d_qk, facts.d_v) == (128, 128)
        and facts.is_fp8
        and not (facts.invalid or facts.is_backward or facts.is_mxfp8)
        and facts.dtype in (data_type.FP8_E4M3, data_type.FP8_E5M2)
    )


@dataclass(frozen=True)
class Geometry:
    implementation: str = NAME
    template: str = TEMPLATE_NAME
    kernel_file: str = KERNEL_FILE
    lowering_row_name: str = LEGACY_ROW
    query_tile: int = MAX_ROWS
    kv_tile: int = KV_TILE
    cga: int = 1
    flavor: tuple = (128, 128)
    native_d64: bool = False
    runtime_scale: bool = False

    def canonical_knobs(self, knobs):
        # The body always packs the KV head's query rows; split_kv is the one tuning axis.
        return replace(
            knobs,
            tile_m=self.query_tile,
            tile_n=self.kv_tile,
            cga=1,
            pack_gqa=True,
            sched_policy=SCHED_NATURAL,
            split_kv=1 if knobs.split_kv is None else knobs.split_kv,
        )

    def compiled_mismatch(self, template, params, knobs):
        # By name: config imports this module, so importing config here would close a cycle.
        own = f"{__package__}.config"
        config = dict(template=template, query_tile=self.query_tile, kv_tile=self.kv_tile, split_kv=params.split_kv)
        expected = dict(template=self.template, query_tile=knobs.tile_m, kv_tile=knobs.tile_n, split_kv=knobs.split_kv)
        if (type(params).__module__, type(params).__qualname__) != (own, "TemplateParams"):
            return config, f"compiled parameters belong to {type(params).__module__}, expected {own}"
        return config, None if config == expected else f"expected {expected}"


def geometry(facts, knobs=None) -> Geometry:
    return Geometry()


def mismatch(facts, knobs):
    if not in_domain(facts):
        return f"{NAME} requires D128 per-tensor FP8 (E4M3 / E5M2) on SM90"
    if knobs is not None:
        if knobs.tile_m not in (None, MAX_ROWS) or knobs.tile_n not in (None, KV_TILE):
            return f"{NAME} requires TILE_M={MAX_ROWS} and TILE_N={KV_TILE}"
        if knobs.cga not in (None, 1):
            return f"{NAME} requires one-CTA clusters"
        if knobs.sched_policy not in (None, SCHED_NATURAL):
            return f"{NAME} walks its KV split in natural order"
        if knobs.pack_gqa is False and facts.h_q != facts.h_kv:
            return f"{NAME} always packs the KV head's query heads"
    return None


def declaration_mismatch(facts):
    if facts.thd:
        return f"{NAME} serves dense Q"
    if query_rows(facts) > MAX_QUERY_ROWS:
        return f"{NAME} serves at most {MAX_QUERY_ROWS} query rows per KV head (H_q / H_kv x S_q); graph has {query_rows(facts)}"
    if facts.window_left is not None and not facts.causal:
        return f"{NAME} serves a sliding window only on the causal diagonal (right bound 0)"
    grid = grid_mismatch(facts.b, facts.h_q, facts.h_kv, facts.s_q)
    if grid is not None:
        return grid
    if facts.has_paged_kv and not page_served(facts.page_size):
        return f"{NAME} pages are 8, 16, 32, 64 or a multiple of 128 tokens; graph has {facts.page_size}"
    if facts.scale is not None and facts.scale < 0:
        return f"{NAME} requires a positive attn_scale"
    return None
