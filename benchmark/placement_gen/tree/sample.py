# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Draw study cells for SM100 paged d128 GQA causal prefill classes (CPU only; run in the tree the study times).

A drawn cell is kept when its class is one of CLASSES, a placement_table entry for its class decides it (place() differs
between lookup -> True and lookup -> False), the paged split chooser leaves it unsplit, and its work and KV bytes fit the
per-call budget. CLASSES is a JSON list of class-key reprs, or a study id whose TABLE entries name them. Cells carry
``cls`` (the class key repr) and ``split`` (the given name). Use a new seed and head counts no earlier split used for a
holdout.
Usage: sample.py <part cc, e.g. 10.0> <classes json | study id> <split name> <seed> <h_kv,...> <cells per class> <out.json>
"""

import json
import os
import random
import sys
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cells as C  # noqa: E402
from cudnn.sdpa import placement_table as pt  # noqa: E402
from cudnn.sdpa.fwd import placement as pl  # noqa: E402
from cudnn.sdpa.fwd.engines import ENGINE_SPECS  # noqa: E402
from cudnn.sdpa.fwd.heuristics import paged_thd_split_choice  # noqa: E402

ROW = "sdpa_fwd_prefill_sm100"
SPEC = next(s for s in ENGINE_SPECS if s.name == ROW)
SMS = {(10, 0): 148, (10, 3): 152}
MAX_FLOP, MAX_KV_BYTES = 3e13, 12e9


def table_reaches(f):
    out = []
    for v in (True, False):
        with mock.patch.object(pt, "lookup", lambda *a, v=v, **k: v):
            out.append(pl.place(SPEC, f))
    return out[0] != out[1]


def work(c):
    q, kv = C.live_lens(c)
    flop = sum(4 * 128 * c["h_kv"] * c["g"] * (a * b - a * a / 2) for a, b in zip(q, kv))
    return flop, sum(kv) * c["h_kv"] * 128 * 2 * 2


def draw(rng, hkvs):
    square = rng.random() < 0.25
    s_q = rng.choice(
        [1, 2, 3, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192] + ([12288, 16384] if square else [])
    )
    if square:
        s_kv = s_q
    else:
        s_kv = min(131072, max(s_q + 1, int(s_q * rng.choice([1.25, 1.5, 2, 3, 4, 8, 16, 32, 64, 256]))))
        if rng.random() < 0.35:
            s_kv = max(s_q + 1, rng.choice([1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]))
        if rng.random() < 0.3:
            s_kv += rng.randint(1, 127)  # off the 128-key tile
    c = dict(
        dtype=rng.choice(["bf16", "f16"]),
        g=rng.choice([3, 4, 5, 6, 7, 8, 16]),
        h_kv=rng.choice(hkvs),
        b=rng.choice([1, 2, 3, 4, 6, 8, 16, 32, 64]),
        s_q=s_q,
        s_kv=s_kv,
        page=rng.choice([16, 32, 64, 128]),
        pool=rng.choice(["hnd", "nhd"]),
        qlay="thd" if rng.random() < 0.8 else "padded",
        decl=rng.choice(["exact", "exact", "none", "bounded_wide", "bounded_small"]),
        fill=rng.choice([0.5, 0.75, 1.0]),
        qfill=rng.choice([0.5, 1.0]),
    )
    if c["decl"] == "bounded_small" and not C.bounded_small_ok(c):
        c["decl"] = "bounded_wide"
    if c["qlay"] == "padded" and c["decl"].startswith("bounded"):
        c["decl"] = "none"  # FlashInfer's bounded graphs are THD
    return c


def keyed(c, cc):
    """The cell's class key when the table decides it, else None."""
    f = C.facts(c, cc, SMS[cc])
    key = pt.class_key(ROW, f)
    if key is None or not table_reaches(f) or paged_thd_split_choice(SPEC.capabilities, f)[0] > 1:
        return None
    flop, kvb = work(c)
    return None if flop > MAX_FLOP or kvb > MAX_KV_BYTES else key


def classes_of(arg, cc):
    if os.path.exists(arg):
        return set(json.load(open(arg)))
    return {repr(k) for k, e in pt.TABLE.items() if e.study == arg and k[1] == cc}


def main():
    cc = tuple(int(v) for v in sys.argv[1].split("."))
    classes, split, seed = classes_of(sys.argv[2], cc), sys.argv[3], int(sys.argv[4])
    hkvs, per_class, out = tuple(int(v) for v in sys.argv[5].split(",")), int(sys.argv[6]), sys.argv[7]
    rng, want, got, seen = random.Random(seed), dict.fromkeys(classes, per_class), [], set()
    for _ in range(100_000 * max(1, len(classes))):
        if not any(want.values()):
            break
        c = draw(rng, hkvs)
        sig = json.dumps(c, sort_keys=True)
        if sig in seen:
            continue
        k = keyed(c, cc)
        if k is None or want.get(repr(k), 0) == 0:
            continue
        want[repr(k)] -= 1
        seen.add(sig)
        got.append(dict(c, cls=repr(k), split=split))
    json.dump(got, open(out, "w"))
    print(cc, split, len(got), "cells;", "short:", {k: v for k, v in want.items() if v})


if __name__ == "__main__":
    main()
