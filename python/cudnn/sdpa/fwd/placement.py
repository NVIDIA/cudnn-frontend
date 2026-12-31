# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where the SDPA-forward family's proposals stand against the cuDNN backend, per measured shard.

:func:`place` answers one question for a graph the row admits: do FROST's proposals go ahead of
the backend's own block (``LEAD``) or behind it (``TRAIL``)? ``engines/heuristics._assemble`` then
splices the backend block where the family's :data:`~cudnn.engines.heuristics.BACKEND` marker sits.
Participation is not decided here -- an engine that admits the graph is always in the list, and
``build_plans`` walks past a declined entry -- only the default winner is.

Thresholds are tunable performance policy. The dense SM100 and SM90 shards below were re-fitted
2026-10-05 on a full B200 (148 SMs, 1000 W) and H100 SXM (132 SMs, 700 W): public cuDNN 9.27.0.42,
CuTeDSL 4.8.0, CUDA 13.4, BF16 BSHD, CUDA-graph replay of the backend's heuristic pick vs the
first FROST plan, warm and 512 MiB-flushed, ~1,100 cases plus a 140-case off-grid hold-out (MR
description has the tables). GPU time only, no host enqueue. Re-evaluate offline when kernels or
backend versions change; unit tests exercise placement-marker contracts with synthetic verdicts
rather than pinning workload winners.

SM100 f16/bf16 row (B200; SM103 runs the same thresholds, not re-measured there):

- decode-shaped, ``2 <= s_q <= 16``, dense or paged: 0.02-0.65 on every cell (llama d128, qwen35
  d256, gpt_oss d64, deepseek_v4 d512; q = 2, 3, 4, 8, 16; kv 2k-128k; b 1-128). The backend has
  no decode-class engine for ``s_q > 1`` and serves these rows with a prefill-class one, so
  FROST leads at every cache length. Short caches (B200, public cuDNN 9.26.0.51, this tree at
  a3a52aa88, bf16 paged KV, page 16, declared max KV 1024, CUDA-graph replay, kernel time,
  2026-10-06; 500 / 1000 live tokens): 64/4 d128 with two or four rows runs 17-25 us on the decode
  tile against 25-42 us (b = 1), 68-122 us (b = 8) and 223-412 us (b = 32) on the backend; 64/8
  d128 at b = 32 29-45 us against the same backend times; 32/2 d256 21-32 us against 43-78 us
  (b = 1), 105-195 us (b = 8) and 350-716 us (b = 32). The backend's time grows with b x KV
  like a prefill kernel; the tile's with the live tokens of one request.
- ``s_q == 1``, d512 (exact or the d320-d448 envelope): FROST wins once enough KV tokens are in
  flight, ``b * h_kv * s_kv >= 16k`` with >= 32 query heads (0.57-0.94 at the bound, 1.02-1.04 below)
  or ``>= 32k`` with fewer (0.56-0.92; 1.09-1.13 below); a single KV unit needs twice that. Both
  this and the d256 rule rely on split-KV: an ``s_kv`` off the KV tile cannot split, and unsplit
  small launches lose (b = 3, h_kv = 1, kv 12000: 1.98x d512; 12 units: 2.03x d256), so those need
  16 units (d512) or 32 (d256).
- ``s_q == 1``, PAGED d512 on the swap-AB decode tile (bf16, cc 10.0, GQA group <= 16, pages >= 8 keys): LEAD.
  Pre-registered holdout (B200 1000 W, cuDNN 9.30, CUDA-graph replay of HBM-cold layers, 2026-12-23; 47 cells, heads
  8/1 16/2 32/4 16/1 8/2 8/4, b 1-160, KV 1.5k-200k off the tile, pages 16-64): FROST's first plan ran 0.39 of the
  backend's pick at the geomean, worst 0.76; same-plan control spread <= 1.3 %. A second fresh holdout (41 cells, b 4-256,
  KV 1k-160k) ran 0.37, worst 0.49. f16, cc 10.3 and wider groups were not measured and keep the rules below.
- ``s_q == 1``, PAGED d192 x 128 half on the swap-AB decode tile (cc 10.0 / 10.3, MHA or a group dividing 128, pages >= 16 keys,
  ``b * h_kv * s_kv >= D192_DECODE_MIN_KV_WORK``; swap_ab ``contract.d192_decline``): LEAD. Train: 52 near_best cells
  (B200 / GB300 / GB200, page 16) where the tile ran 0.43-0.78 of the backend at or above the bound (one cell 1.06) and
  0.90-1.42 below it. Pre-registered holdout (2026-12-27, cuDNN 9.30.0.32, CUDA-graph replay; 120 seeded cells, b 1-128, KV 1k-262k,
  pages 16-128, head pairs outside the train set): the 61 in-domain cells ran 0.634 (B200 1000 W) and 0.665 (GB300) of the backend
  at the geomean, worst 0.917 / 0.952; the 59 others were unchanged.
- ``s_q == 1``, PAGED d512 off that envelope (the d512 kernel's PAGED_KV specialization, #1093): the role-split
  prefill tile serves it and loses to the backend's paged decode engine on the FlashInfer shape (B200, public cuDNN
  9.26.0.51, CUDA-graph replay, kernel time, 2026-10-07; b = 8, 64/1 and 64/8 heads, page 16, bf16, mixed KV <= 4096:
  77.8 vs 65.1 us and 136.9 vs 102.5 us) -> TRAIL; the
  dense d512 rule above was fitted on dense K/V and does not transfer. Multi-token paged d512
  keeps the decode-shaped LEAD (the backend's multi-token path is prefill-class there too).
- ``s_q == 1``, d256: ``units = b * h_kv``; ``units >= 32`` wins 0.52-0.95, ``4 <= units < 32`` wins
  once ``units * s_kv >= 2**16`` (0.74-0.97), fewer units lose up to 128k (1.07-2.9).
- ``s_q == 1``, d64 / d128 / d192: the backend decode engine is ahead (1.04-2.4x) -> TRAIL.
- prefill, d512 and its d320-d448 envelope: 0.32-0.65 on every cell from a 2k cache; below that FROST
  still wins from ``b * h_q * s_q >= 4096`` query rows (0.39-0.88; 2048 rows lose 1.14-1.24).
- nonpaged THD prefill, exact d512, BF16, self-attention (Q and KV share one declaration), GQA groups up to 8, a
  declared extent from 256 and a declared batch up to 2 on B200 / B300 (cc 10.0 / 10.3) or 16 on Rubin (cc 10.7):
  FROST's d512 2x2 body ran 0.29-1.01 of the backend in GPU time (0.31-0.93 on Rubin), over TransformerEngine's
  capacity-shaped declaration and a tight one, causal (either corner) or mask-free, live lengths 8 tokens and up. A
  larger batch loses on short sequences the host cannot see (up to 1.33 at batch 3-8 on B300, 1.24 at 64 on Rubin) and
  keeps TRAIL, as do shorter THD queries, wider groups, windows and sinks (issue #3143).
- chunked prefill (``s_q < s_kv``), d64-d256, by launch size in 128-row Q tiles
  ``b * h_q * ceil(s_q / 128)``: ``<= 128`` tiles win from a 4k cache (0.30-0.89); 256+ tiles lose
  1.02-1.07 for d64/d128. d256 chunks win at any launch size (0.90-0.99, 2 of ~45 cells 1.00-1.04).
- dense squares d64-d256: parity to 1.07 (d64/d128 1.0-1.07, d192 0.98-1.08, d256 0.96-1.08), sliding
  window 2.8x -> TRAIL. Ragged prefill keeps the backend unless a split rule below applies.
- paged THD, exact d256 BF16, causal bottom-right without Stats/SWA/sinks: a separate public
  cuDNN 9.26.0.51 follow-up (2026-09-27, CuTeDSL 4.7, CUDA 13.0, CUPTI graph replay with L2
  flushed) measures 0.52-0.72 against the backend across per-rank heads 16/2, 8/1, 4/1, 2/1,
  HND/NHD pools and page sizes 16/128. The matrix includes full 2k/8k, mixed full and
  B4 Q2k/KV16k; a 32k endpoint at 16/2 uses HND/page128. Independent B2/B3 full/chunk and
  irregular-length controls confirm the bounded interpolation below. This is a cuDNN route improvement, not a uniform win over
  FA4/TRTLLM. Keep unmeasured graph features and larger declarations backend-first.
- paged THD, exact d128 BF16, full or near-full prefill (512 <= Q <= 8192, Q <= KV <= 2Q), B1..4, 16..64 query
  heads at GQA4/8, bottom-right causal without window or sink, page 16 or 64, cc 10.0 or 10.3: packed FROST
  leads (#1809). Longer prefixes stay on the split-selection path.
- paged THD, exact d128 BF16, B1..4 with 4..64 query heads and integral GQA1/2/4/8/16:
  prepared single-CTA split plans cover Q64..1024 and KV2K..32K, with or without
  packed Stats. The shared split rule below owns the measured shape/layout
  limits; graphs lead the backend only when that rule selects splitting.
- nonpaged THD, exact d192/v128 BF16 with equal Q/KV head counts: the shared
  nonpaged split rule bounds the measured short-query/long-cache shard. Its
  single-CTA split leads the backend with or without packed Stats. Exact
  d128/v128 BF16 Blackwell prefixes without Stats reuse this first-wave rule
  for integral GQA1/2/4/8 and fixed graphs (B200, released cuDNN 9.27).
  The existing order remains when there is no first-wave split to use.
- nonpaged THD, exact d256 BF16, bottom-right causal without window, sink or right band, integral GQA or MHA,
  Q >= 256 tokens per request, KV > 512: unsplit FROST leads. Shorter queries, KV <= 512 and FP16 keep the
  backend first.
- nonpaged THD, d128 half, bottom-right causal GQA2/4/8/16 without window, sink or right band (the
  groups whose first plan is packed): unsplit
  FROST leads at KV > 512 with b * h_q * s_q >= 110 query rows per SM, or Q >= 256 at KV >= 1024 (B200,
  cuDNN 9.27, 2026-10-08: 90 qualifying cases, 0.44-1.00 warm, median 0.89; one cold 1.10 at warm 0.99;
  a 68-SM SM100: 19 of 31 small launches lead at 0.40-0.95, none slower; B300: 48 leads at 0.25-0.95).
  Smaller launches lost up to 1.54x; GQA1 and non-causal graphs (unpacked) keep the backend first.
  GQA2 (packed since 2026-10-09) also needs KV >= 4096: B300, 72 cases, packed 0.53-0.97 there; on a
  1-2k cache large batches lost up to 1.26x.

On B300 (cc 10.3) generated ``placement_table`` entries lead bf16 dense prefill-phase d192 and windowed d64 (study
sm103_dense_prefill_bf16_20261107), measured on that part. Windowed d192 GQA keeps the prior order after a holdout
regression; the rules above answer the rest there, f16 included.

SM120 f16/bf16 row (RTX PRO 6000, 188 SMs): 0.16-0.69 on every model and phase, with two measured
exceptions: ``s_q == 1`` at b = 1 loses 1.13-1.85 on every head dim (fewer than 8 KV units), and the
d512 row with a 128-wide GQA group (DeepSeek-V4 "pro", 128 query heads over one KV head) lost
5-10x at every batch before #2456 (re-measured below); sliding-window dense squares (gpt_oss 2k x 2k, 8k x 8k) are 1.28-1.48 -> TRAIL
on those three, LEAD everywhere else.
Re-measured 2026-10-08 against public cuDNN 9.27.0.42 (same part, CUDA-graph replay, 399 cases incl. a
random hold-out): prefill and ``2 <= s_q <= 16`` still lead (prefill median 0.42, decode-shaped
0.02-0.45 for d64/d128/d256), but ``s_q == 1`` changed: d64/d128 decode is backend-first at every
batch (FROST 0.96-3.5x), query groups the tile does not divide (5, 6, 12) re-read K/V per head unpacked
(1.5-5.6x), and d256 needs 12 KV units -> TRAIL outside those (mean regret over the 399 cases 8.5% -> 2.2%). The
hold-out informed these bounds, so it is no longer out-of-sample. The d512 one-KV-head shortcut keeps its 128k bound: 32/1 heads won 0.29-0.75 from
6k KV here but ran 1.31x slower at 6k on an RTX 5090.
SM120 PackGQA now also packs those groups (tile_q % G != 0); packed, they still trail at d256:
FROST/backend 1.00-1.44 over G = 3 / 5 / 6 / 12, b 1-16, KV 4k-128k (2026-10-20, same part and cuDNN, SM
and memory clocks locked, profiler kernel time, median of three alternating pairs, CV <= 0.6%): 1.35-1.44 at
b = 1 on a 4k cache, within 2% from 64k or 8 batches up -> still TRAIL.
The 16- / 32-row decode tile leaves ``s_q == 1`` backend-first: FROST/backend 0.96-1.25 over 120 cases
(GQA 2 / 4 / 6 / 8, d64 / d128 / d256, b 1-16, KV 4k-128k; RTX PRO 6000 Server Edition, SM / memory clocks
locked at 2100 / 12481 MHz, cuDNN 9.27.0.42, profiler kernel time, median of three alternating pairs, CV <=
1.2%): 1.11-1.24 at b = 1 on a 4k cache, within 4% from a 64k cache, and the d256 leads at 12+ KV units
run 1.00-1.05 -> the rule above stands.
d512 ``s_q == 1`` over one KV head with a group wider than 64, re-measured 2026-11-12 after SM120 partial PackGQA
(#2456, #2486) on the RTX PRO 6000 Server Edition (cuDNN 9.27.0.42, CUDA-graph replay): the 128-wide group now packs and
runs 0.16-0.70 of the backend over b 1-128 and KV 2k-131k, and 0.16-0.37 on two off-lattice holdouts -> LEAD. Groups the
128-row tile holds with rows to spare stay TRAIL: 96/1 won the train lattice (0.26-0.78), but 112/1 at b 96 and KV 49k-100k
ran 1.27-1.30x (split 4-8 there; split 1 at KV 20k ran 0.79).

Dense (padded, non-THD) half queries over paged K/V on the SM120 prefill body (past the 16 / 32-row decode tile) are placed by
``_sm120_paged_dense_q_lead`` (study sm120_paged_dense_q_20261213, RTX PRO 6000 Server, CUDA-graph replay, FROST against cuDNN
9.24.0.43 / 9.30.0.22, eng8 / eng11 leading): half K/V matching Q, bottom-right causal, equal D64 / D128 heads, pages of
16 / 32 / 64 tokens, caches of 1k-64k, and b * h_q 64-row query tiles within one wave of SMs; D128 also needs 256 query rows (shorter ran up to 1.65x).
Past one wave FROST still won most cells, by the tile and packing the plan picks: on 188-SM parts, D64 graphs past 16 query rows
and D128 from 256 on the 128-key tile key on the first FROST plan's query tile and packing (``placement_table._sm120_dense_q_plan``)
and the entries of studies sm120_dense_q_plan_20261215 / _v2_20261217 answer the classes they timed (f16 those of v2); this rule
decides the rest (other SM counts, off-tile caches, D128 plans other than the unpacked 128-row GQA tile, D64 f16 plans on the 64-row
tile).
168-cell lattice (b 1 / 8, heads 32/8, 64/8, 32/32, 8/1, s_q 16-4096, KV 1k-32k): 36 led at geomean 0.58, worst 0.67 / 0.71;
56-cell seeded holdout (bf16 / f16, groups 1-16, b 1-16, pages 16-64, ragged caches, KV 2k-64k): 10 led at geomean 0.56, worst
0.71 / 0.82 (9.24 / 9.30).
Padded D192 MTP rows (2-16) the decode tile declines (s_q * G past 32) take ``_sm120_paged_mtp_d192_lead`` instead (study
sm120_paged_mtp_d192_20261225, groups 8 / 16, b 1-128, KV 2k-131k, pages of 16, no band or a 511-key band, eng8 leading): they lead
once b * h_kv reaches 16. 250 of 640 train cells changed at 0.26 of the default's time (worst 1.02); at b * h_kv 8-15 they ran up
to 1.31x. A 192-cell seeded holdout (pages 16-64, windows none to 511, KV 1k-131k) changed 101 at 0.23 / 0.22 (worst 0.63 / 0.64;
cuDNN 9.30.0.32 / 9.24.0.43).
D192 / V128 MTP past the decode tile (``_sm120_paged_mtp_d192x128``: bottom-right causal or unmasked) leads when its first plan packs
the group; an unpacked first plan reads K/V once per query head and trails eng8 (0.63x on one holdout cell). ABBA holdouts on
RTX PRO 6000 Server, cuDNN 9.30.0.32: 100 cells changed at 7.27x (packed split 9.86x, packed unsplit 3.67x); a second draw of 104
under the packed condition changed 99 at 6.80x, worst 1.99x.
THD queries over paged K/V (D <= 256) are placed by ``_sm120_paged_thd_lead`` (study
sm120_paged_thd_prefill_20261207, RTX PRO 6000 Server, CUDA-graph replay, FROST against cuDNN 9.24.0.43 / 9.30.0.22, both
leading eng8 here). The unpacked 128-row tile reads the cache once per query head, so it wins only when the backend leaves SMs
idle. Up to 256 query rows (396-cell lattice, s_q 1-256, b 1 / 8 / 32, KV 8k / 64k) D64 without a window or sink leads within
one wave of b * h_q * ceil(s_q / 128) units: 0.79-0.86 / 0.86-0.94. Every other short cell trails: s_q == 1 (1.0-5.3x),
more than one wave (0.97-1.15), sink plus window (0.85-1.7), D128 (1.5-2.2x below 128 rows, 0.98-1.33 from 128). Longer queries
(150 nightly-shaped cells) lead ragged batches (0.52-1.01) and, behind eng8 only, one D64 sequence up to three waves (0.48-0.93,
windowed included); one sequence behind eng11 runs 0.91-1.16 and trails, as does D128 (0.98-1.02). A seeded 64-cell holdout
(s_q 3-224, b 2-16, groups 1-8) led 10 cells, all faster (worst 0.89 / 0.97), and trailed none faster on both. The placed default
measured 0.898 / 0.919 of the backend's time on the 150 cells (worst 1.007 / 1.000).
One unmasked D128 sequence past 256 query rows without a right band leads over at least 4096 keys while its units fill at most
half a wave, on the launch every changed cell ran (the unpacked 128-row tile with a KV split; another plan, such as FALLBACK's, trails)
(study sm120_paged_thd_single_d128_20261225, b 1, groups 1-10, s_q 512-4096, KV 8k-131k, eng8 / eng11 leading): 21 of 140 train
cells changed at 0.32 of the default's time (worst 0.57); a launch up to one wave ran up to 1.08x, and up to two 1.12x. A 64-cell
seeded holdout changed 3 at 0.37 / 0.35 (worst 0.41 / 0.35; cuDNN 9.30.0.32 / 9.24.0.43).
Short GQA queries pack the group into each 128-row tile (``_sm120_paged_thd_packed_lead``; study sm120_paged_thd_pack_20261208,
same GPU, eng8 on every cell on both backends). Over 89 GQA cells (s_q 16-256, D64 / D128, groups 4 / 8 / 16, pages 16 / 64)
packing ran 0.17-1.06 of the unpacked tile's time up to 64 query rows and 0.99-1.06 from 128. Plain D64 up to 64 query rows
with at least 64 packed units (b * h_kv * ceil(s_q * G / 128)) ran 0.19-0.89 of the backend's time (unpacked 1.03-1.20);
plain D128 up to 32 rows from group 4 ran 0.37-1.02 from 128 packed units (the ledger below covers 64-127). Group 2 and D128 at 33-64 rows trail once the launch fills 64 units.
Smaller launches, packed or not, split KV on the general tile (study sm120_paged_thd_split_20261210, same GPU and backends):
unsplit they ran near 1.75x of the backend's time at D128, and over 48 D128 GQA cells of 8-256 packed units the best forced
split ran 0.09-0.52. Under 64 units D64 leads from 512 keys and D128 from 2048 keys; the D128 floor comes from a holdout cell
whose 768-key cache led at 1.22 / 1.24. A seeded holdout found the unpacked narrow rule leading 256-key caches at 1.04-1.13,
so that rule now needs 512 keys. A 192-cell ABBA ledger (120 fit cells and a 72-cell seeded holdout; D64 / D128, s_q 2-128,
b 1-32, groups 1-16, KV 768-100k, pages 16-64) placed 0.397 / 0.413 of the backend's time on 9.24 / 9.30: 146 cells led at 0.297 / 0.313
(worst 0.887 / 0.966) and no cell exceeded 1.011 / 1.032 (holdout alone 0.505 / 0.522). THD decode-shaped graphs key as
unpacked in the placement table: the decode tile is dense-only.
One-row THD queries (s_q == 1) trail on the unpacked tile, but GQA graphs lead on the packed KV split while b * h_kv stays within
SM120_PAGED_THD_SQ1_MAX_UNITS (D64 64, D128 32), with the split rule's cache floors (study sm120_paged_thd_sq1_20261223, RTX PRO 6000
Server, cuDNN 9.30.0.32, CUDA-graph replay, 416 cells: groups 3-8, b 1-64, KV 1k-64k, page 16). Led cells ran 0.07-0.85 (D64) /
0.12-0.62 (D128) of the backend's time. Past the bound D64 ran 0.92-1.31 and D128 at 64 units 0.58-2.21; D128 caches under the
split floor (1k keys) ran faster but stay trailed with the floor.
The D256 tile leads every bottom-right causal THD launch with s_q > 1 whose first plan packs the GQA group
(``SM120_PAGED_THD_PACKED_D256``; heuristics._sm120_thd_packed: s_q <= 64, no window or sink, a packed launch of at least 64 units
or a split), short queries included (study sm120_paged_thd_d256_pack_20261223, RTX PRO 6000 Server, cuDNN 9.30.0.32, CUDA-graph
replay, 294 cells: groups 3-8, b 1-64, KV 1k-32k, s_q 1-64, page 16). The 109 launches it adds ran 0.26-0.98 of the backend's
time (geomean 0.41). It also leads every such launch whose first plan splits KV, one-row queries and MHA included: over heads 16/16,
32/8, 24/8, 12/2, 8/1 and 64/8, s_q 1-512, b 1-16 and KV 4k-131k, 347 of 384 cells changed and ran 0.25 of develop's default time
(geomean, 0.07-1.01) and at most 1.01 of the backend's (study sm120_paged_thd_d256_split_20261223, same GPU, cuDNN 9.30.0.32).
The split runs from 4k keys under that mask only, a one-row graph without a mask included (the same function;
heuristics.sm120_d256_split_mask, _SM120_PAGED_THD_D256_SPLIT_MIN_KV). A packed, unsplit one-row plan
leads from ``SM120_PAGED_THD_D256_SQ1_PACK_MIN_KV`` keys while b * h_kv fits one wave (timed at 8k-32k keys, b 12-16, groups 3-8:
0.89-1.01 of the backend's time). Shorter caches, deeper one-row launches and the other masks were not timed and keep the rules below.
Heads past D128 (D192, D192xV128, D256xV128 on the general tile, D256 on the D256 tile) follow ``_sm120_paged_thd_wide_lead``
(study sm120_paged_thd_wide_20261208, same GPU and backends, 409 / 369 cells: s_q 16-32768, b 1-16, KV 512-131k, windows 128 /
512 / 1024, sinks). They lead from 64 query rows once the units fill half the SMs; 246 / 214 cells led at 0.30-1.05 of the
backend's time (geomean 0.62 / 0.61). They trail 16 query rows (the backend at 0.45-1.14 of FROST's time), fewer units
(0.64-1.14), and D_v < D_qk under a band shorter than 512 (0.74-0.94; a 512 band led at 0.87, a sink alone does not matter).
Up to 256 query rows they also trail a band, a sink and caches under 512 keys. Two seeded holdouts set that clause: the
first (64 cells) led four such cells at 1.08-1.23 of the backend's time (96-key caches, bands 512-2048), the second (48)
led banded short cells at 0.43-0.89 and a sink at 1.18, so the region is mixed and only plain short cells lead (0.45-0.83
over 27 fit cells). The placed default measured 0.748 / 0.749 of the backend's time over the fit cells (worst 1.05); under
the final rule the holdouts lead 36 / 16 cells at 0.66, worst 1.02 / 1.00. A second study (sm120_paged_thd_wide_v_20261208,
436 cells, the backend eng8 on every cell) adds V wider than QK and partial query tiles. D64 x V192 / V256 ran 0.27-0.82 of
the backend's time and follow the rule above. D128 x V192 / V256 lost up to 2.9x below 2048 query rows or two waves of units
and lead only past both (0.62-0.92). D_v < D_qk with up to eight query tiles, the last at most half full, trails: 2-3 tiles
(s_q 129-192, 257-320) ran up to 1.21, and an ABBA ledger (144 seeded cells) found 1.52 at one tile (s_q 64) and 1.08 at
seven (s_q 777); full tiles at those sizes led at 0.72-0.99 and 24 tiles with a short tail at 0.71-0.96. Over the study the
placed default led 258 cells, worst 0.99. Up to 64 query rows D_v < D_qk instead runs one 64-row tile per sequence
and head (heuristics._sm120_prefers_tile_m_64: 0.75 of the 128-row tile's time unsplit, 57 of 59 cells faster; past 64 rows 1.12;
study sm120_paged_thd_wide_m64_20261211, 168 seeded cells, s_q 2-128, b 1-32, KV 512-32k, groups 1-16, bf16 / f16; bottom-right
causal only). Plain launches within one wave of b * h_q tiles lead with the KV split; fuller launches ran 0.78-1.32 and trail.
A sink, or a left band of at least SM120_PAGED_THD_WIDE_MIN_WINDOW keys, leads the same one wave unsplit (the THD split
heuristic excludes them) over caches of SM120_PAGED_THD_WIDE_M64_MASKED_MIN_KV to _MAX_KV keys, pages of 16-64 keys and at least
SM120_PAGED_THD_WIDE_M64_MASKED_MIN_UNITS tiles (study sm120_paged_thd_wide_m64_masked_20261213, h 32/4, page 32, KV 8k / 32k, b 1-8,
s_q 16 / 64): within one wave a sink ran 0.62-0.74 and bands of 511-2047 keys 0.74-0.98 of the backend (worse of 9.24 / 9.30);
bands of 127 / 255 keys ran 1.00-1.21, and every mask past one wave (b * h_q tiles 192-256) 1.03-1.75.
Top-left causal, mask-free and widened right bands were not measured there and trail, as do other D_v < D_qk widths (D256/V248
pads to the all-compute body), and padded Stats, which have no THD split. A 124-cell ABBA ledger
(s_q <= 64, 88 fit and 36 holdout cells) placed 0.655 / 0.654 of the backend's
time on 9.24 / 9.30: 55 cells led at 0.385 / 0.384 (0.10-1.02 / 0.09-1.01; the holdout's 14 at 0.12-0.64), and no trailed cell
exceeded 1.034 / 1.017. Dense queries over paged K/V at these widths were not measured and trail with the rule above. Paged
decode-shaped graphs that fit the decode tile keep the rules below and study sm120_decode_20261112's entries. The rule covers
head dims the decode tile can take (d <= 256): wide paged MLA (d512 / D576xV512) runs a different body and leads its MTP rows,
0.04-0.40 of the backend over 108 nightly cells (deepseek_v4, kimi_k3, s_q 2-4, groups 8-128, run 534 and run 540).
Paged d128 MTP whose packed rows pass the 32-row decode tile (``placement_table._sm120_paged_body``) leads ahead of its ``gqa_body``
entries wherever its first plan splits KV: plain bottom-right causal launches of up to heuristics._SM120_PAGED_BODY_SPLIT_MAX_UNITS packed
128-row units, on the smallest packed tile holding the rows (else the 128-row tile) and its narrowest KV tile (study sm120_paged_body_split_20261223, RTX PRO 6000 Server, cuDNN 9.30.0.32,
CUDA-graph replay, dense Q over paged K/V as FlashInfer's generation call declares it, page 16 / 64, s_q 4-16, groups 5-16,
h_kv 1-16, b 1-64, KV 2k-131k). Those `gqa_body` entries were fitted when the body had no KV split (b 1 then ran 1.5x behind the
backend); split, 357 small launches ran 0.016-0.67 of the backend's time and 0.15 of develop's default (geomean, worst 0.96).
Larger launches keep the unsplit plan and the entries. The same split leads plain D64 / D128 launches whose packed rows fit the
decode tile, up to the same number of KV heads (heuristics._sm120_paged_mtp_off_decode): over groups 2-16, S_q 2-8, h_kv 1-8,
b 1-16 and KV 1k-131k, 672 such cells ran 0.69 of develop's default time (geomean, 0.48-1.00) and 0.01-0.55 of the backend's
(study sm120_paged_decode_boundary_20261223, RTX PRO 6000 Server, cuDNN 9.30.0.32, page 16). One-row queries, sinks, windows, caches
shorter than 1k and launches past that bound keep the decode tile.
bf16 paged d128 MTP (``2 <= s_q <= 4`` under the bottom-right diagonal, packed GQA, no sink) is placed by the GQA group, ahead
of that guard: FROST's time is flat in the group while the backend's grows with it (b 64, KV 8k, 8 KV heads: FROST 2.26-2.33 ms
at groups 4-8, the backend 1.69 ms at group 4 and 3.17 ms at group 8). From group 4 FROST leads at any size; groups 2 / 3 lead
up to 2^5.5 tiles and trail above (up to 1.13-1.14 there). Study sm120_paged_d128_mtp_v6_20261117 (RTX PRO 6000 Server, cuDNN
9.24.0.43; groups 2-16, 707 train cells, a 72-cell holdout of groups 5-16 scored once: 49 changed at 0.42 / 0.44 geomean on /
off the 128-key tile, worst 1.06) set group 6 under the old paged split; once split 1 priced its own rate (groups 4 / 5 had lost
1.06-1.52 unsplit), v7 re-timed groups 2-5 above 2^5.5 tiles and lowered it to 4 (178 train cells, a 64-cell holdout of new
head pairs: 32 changed at 0.78 / 0.82, worst 1.03). Group 16 at s_q 4 runs FROST's prefill body there, at 0.35 of the backend.

SM90 f16/bf16 row (H100 SXM; d512 only, the row floors its envelope at 256): prefill 0.22-0.40 and
``2 <= s_q <= 16`` 0.02-0.63 on every cell. There is no split-KV on SM90, so ``s_q == 1`` wins only
with ``b * h_q >= 512`` query rows in flight (0.25-0.95); 256 rows are parity (0.96-1.11) and fewer
lose up to 33x. THD, sliding window, sinks and envelope widths below 512 were not measured -> TRAIL.

SM90 f16/bf16 row, exact dense d128 (#378's D128 template, the row's 128 x 128 tile): generated ``placement_table``
entries, study ``sm90_d128_h100_refit_20261114`` (1x H100 SXM, cuDNN 9.27.0; benchmark/placement_gen), answer the
classes where they qualified on the study's fresh holdout: mtp/gqa/causal_br/on always; mtp/gqa/causal_br/off always;
mtp/mha/causal_br/on le (cost 26.006); mtp/mha/causal_br/off le (cost 27.97); mtp/gqa/none/on always; mtp/gqa/none/off
always; mtp/gqa_unpacked/none/on never; mtp/gqa_unpacked/none/off le (cost 23.977); prefill/gqa/causal_tl/on ge (kv
8.293); prefill/gqa/causal_tl/off always. The hand rule ``_place_sm90_d128`` answers exactly the other classes the study
fitted (``SM90_D128_HAND_RULE_CLASSES``): on this study's fresh holdout the rule (the default placement there) beat the
generated single-threshold entries of these classes, worst case per class: prefill by 4 to 18%, mtp by 6 to 11%, verify
by 2.1 to 3.6x; and the table's features (cost, tiles, rows, kv, q) do not carry what it reads (the mean KV tiles per Q
tile of a causal plan, MHA S_q 128). Its own measurements:
(the row's 128 x 128 tile; H100 SXM against cuDNN 9.27,
189 causal and mask-free results from three sessions, 2026-11-11/12): 0.80-1.04 of the backend's time, median 0.944,
on every GQA and MQA graph and on MHA outside two regions -> LEAD. MHA with ``s_q <= 128`` (memory-bound) and causal MHA
with at most 3.5 KV tiles per Q tile (square S <= 768) ran 1.00-1.06, median 1.03, with no win among them -> TRAIL.
The one loss left in LEAD is causal MHA h24 S 1280 at b9 (1.04), where S 1280 at b54-b77 runs 0.97. A d128 graph the
template does not serve (THD, paged KV, split, packed, sink, window, ``s_q == 1``, unpadded bottom-right
``s_q > s_kv``) runs the 64 x 64 tile, the D512 body at head_tile 128 (about 2.3x the backend's time at the median)
-> TRAIL.

SM90 f16/bf16 row, dense exact d128 and d256 with an additive bias in the Q/K/V dtype (``_sm90_bias_lead``), study
``sm90_bias_fwd_20261123`` (H200, cuDNN 9.24.0.43; b 1-16, S_q 32-8192 on and off the tile, S_kv = S_q or 2-4x S_q
unmasked, top-left causal on squares, every broadcast form of the bias, Stats on and off, BF16 and FP16; 640 train
cells, a 164-cell holdout of new head pairs scored once): FROST ran at or below the backend's time on every cell --
train 0.35-0.97, holdout geomean 0.58-0.69 per class, worst 0.90 -> LEAD. FP32 bias (geomean 0.95-1.21 at d128), windows,
sinks, paged or THD K/V, causal off the square and S_q below ``SM90_BIAS_MIN_S_Q`` were not measured -> the rules
above, as before.

SM90 f16/bf16 row, exact dense d256 on the multi-Q body's 128 x 64 tile (``config_sm90.multi_q_d256_lead``), ahead of
the table (whose d256 chunk entries were fitted on the three-warpgroup body): H100 SXM, cuDNN 9.24 and 9.30, ABBA graph
replay of the graph API's default plan against the backend-only plan (eng9); squares of S 1024-16384 on a 16k-token
batch ladder, MHA 16/16 and GQA 32/4, unmasked and causal, BF16 (FP16 at S 4096). From S 4096 with at least 512 Q tiles,
16 cells: 0.917-0.996 of the backend's time, geomean 0.964 (9.24) and 0.965 (9.30) -> LEAD. S 1024-2048 ran 1.00-1.17
on the multi-Q body -> the backend. Per-batch lengths, masks, bias, chunks (S_q != S_kv), fewer Q tiles and D192 (causal
1.02-1.38, unmasked at parity) were not led. Cells the default left on eng9 (eng9 against itself) spread 0.92-1.09 in
the same run.

SM90 f16/bf16 nonpaged THD with shape overrides (``shape_overrides``) behind the backend's engine 9, on the multi-Q owner's
pinned 128-row tile (``SM90_THD_OVERRIDE_LEAD_MIN_DECL_B``): engine 9 pays ~0.18 us per DECLARED batch entry whatever the
live batch (a per-CTA prologue that fences every declared entry's TMA descriptor); the owner does not. H100 NVL, cuDNN
9.30.0.27, BF16 causal GQA 32/8 D128, graph replay, 73 cells of live b 1-256 x S 64-4096 x declared batch (tight, the
power-of-two bound, 256, 4096): the owner ran 0.02-0.83 of engine 9 at declared batch >= 256 except a tight 256 declaration
of 64- / 256-token sequences (1.09-1.14), and 0.94-1.18 at tighter declarations. Leading from 256: worst regret 1.136,
geomean 1.0095 (engine 9 everywhere: 53.8, 1.77) -> LEAD. Paged K/V was not measured -> the rules below.
At FlashInfer's loose declarations (``SM90_THD_OVERRIDE_LEAD_MIN_DECL_KV``: S_kv 65536, S_q 128 or 65536) the owner also
leads below that declared batch. H100 NVL, cuDNN 9.29.0.40 and 9.30.0.38, BF16 bottom-right causal D128, H_q/H_kv 32/8,
32/32 and 64/8, graph replay, 27 cells per backend of live b 1-32 x S_q 4-2048 x S_kv 512-16384 at the power-of-two
declared batch: owner first regret geomean 1.020 / 1.008, worst 1.17 / 1.15 (many query rows on MHA or wide heads), against
engine 9's 1.128 / 1.221 and 1.32 / 1.68. Decode (S_q 1) declarations list no owner plan.
At tight chunked declarations (``SM90_THD_OVERRIDE_LEAD_MIN_DECL_KV_PER_Q``: declared S_kv at least 32x the declared S_q, up to
``SM90_THD_OVERRIDE_CHUNK_MAX_DECL_S_Q``, the declared S_q timed) the owner leads below that declared batch too; squares stay behind
engine 9. H100 NVL, BF16 bottom-right causal D128, H_q/H_kv
32/8, 32/32 and 64/8, graph replay, 30 changed cells per backend of live b 1-32 x S_q 4-16 x S_kv 4096-16384, declared S_q 128 and
S_kv the power-of-two bound, at the power-of-two declared batch and 128: owner/engine 9 geomean 0.801 (9.30.0.38) / 0.872
(9.29.0.40), net time saved 1060 / 137 us, 4 / 9 slower cells, worst 1.10 / 1.19 (+86 / +142 us, MHA 32 x 4-token chunks on a
4096-token cache). Tight squares (S 64-4096, live b 8-128, GQA 32/8 and MHA 32/32, 9.30.0.38, 38 cells) sat at parity, owner
regret geomean 1.020 against engine 9's 1.026, the owner up to 1.14 slower at S 64 -> left on engine 9.
Behind engine 8, on cuDNN 9.24 only (``SM90_THD_OVERRIDE_ENG8_BACKENDS``), the owner leads at every declared batch as an
interim that does NOT meet the near-best bar. H200 SXM and H100 SXM, 9.24.0.43, graph replay, 3+3 ABBA, 312 / 324 of 364
cells (the rest unrun behind an engine-8 fault on a 3.2 GB Q): D64, D128, D192/V128 and D256, MHA and GQA, unmasked and
causal, BF16 and FP16, live batches of 1-256 sequences of 64-4096 tokens, declared batch tight to 4096. Regret geomean
1.024 / 1.029 and worst 1.67 / 1.77, against engine 8's 2.84 / 2.83 and 31.2 / 30.2 (it runs mixed 64-4096-token batches
23-31x slower). The worst cells are 64-129-token sequences, which half-fill the owner's 128-row tile, and batches of one
to four sequences (2-8 us of fixed cost); no declared fact separates them, so no declared-batch floor helps.

SM100 bf16 nonpaged D128 THD with shape overrides and no total-Q bound (FlashInfer's THD override form) leads on cc 10.0
up to a declared S_q of ``SM100_THD_OVERRIDE_LEAD_MAX_DECL_S_Q`` at any declared batch, on GQA groups 1 / 4 / 8
(``SM100_THD_OVERRIDE_LEAD_GROUPS``): the default ran the backend's engine 10 at small declared batches. B200, cuDNN 9.24.0.43,
9.29.0.40 and 9.30.0.38, bottom-right causal, H_q/H_kv 32/8, 32/32 and 64/8, graph replay, declared S_kv 65536 at the
power-of-two declared batch and at 4096. Declared S_q 1 (live b 1-128, S_kv 1024-16384, 42 cells per backend): engine 10 ran
10-180x slower than the device-split single-Q plan (2.7 ms vs 0.12 ms at b 32 x 4096), the same without overrides, and failed to
build on 9.24; regret of the old default geomean 9.3-9.5, worst 181, -> 1.000. Declared S_q 128 (live S_q 4 / 16, 30 cells):
engine 10 (engine 8 on 9.24) ran 1.1-8x slower; geomean 1.47-1.55, worst 5.3-6.9 -> 1.000. Prefill declarations (S_q 65536)
keep their rules: FROST already leads there, and MHA and single 512-token sequences trail engine 10 by 1.07-1.39.

SM90 f16/bf16 nonpaged dense graphs with shape overrides lead wherever the multi-Q owner serves them (D128, D192, D256 on
its pinned 128-row tile): the owner's bounded plan launches on the live extents with TMA bounds clipping loads and stores,
while engines 9 and 8 run the declared extent. Speed, BF16 D128 graph replay (H100, cuDNN 9.30.0.27): at the full
declaration the owner ran 0.96-1.01 of engine 9 and 0.53-0.55 of engine 8; at live 2 of 8 x 512 of 2048 and 4 of 32 x 1024
of 4096 it ran 0.09 / 0.03 of engine 9 and 0.56-0.60 of engine 8. Below cuDNN 9.30.0 ``backend_guard`` keeps the backend
off these graphs (``DENSE_OVERRIDE_WRONG_O_FIXED_IN``, #3448).

SM100 per-tensor FP8 row (B200, E4M3 Q/K/V/O, Amax_O; FROST does not produce Amax_S, so graphs
requesting it keep the backend): prefill d256 0.47-0.58 and d512 0.34-0.49 -> LEAD; d192 0.92-0.99 and
d128 0.98-1.03 squares -> TRAIL. ``s_q == 1``: d128 loses 1.3-2.7x; for d192-d512 the backend has no
engine. Decode-shaped GQA (``s_q <= 16``, dense or paged, measured 2026-10-26 against cuDNN 9.28.0.38, 540
cases: d64 sink +/- SWA128, d128, d256; q 1-16; kv 4k/64k; b 1/32/128; plus the 120 paged d64 sink cases
FROST serves since #1874): ``2 <= s_q <= 16`` FROST wins every d128 (0.03-0.37) and d256 (0.01-0.25) cell ->
LEAD. d64 with a sink wins from 32 KV units (0.06-0.98) and a single SWA query row wins at any batch
(0.06-0.90) -> LEAD; below 32 units the full-cache single row loses 1.20-1.23 unsplit -> TRAIL. Windowed ``s_q >= 2`` below
32 units lost 1.09-1.49 then; study deca_fp8_d64_sink_swa_20261207 (B200, B300, cuDNN 9.24.0.43 and 9.30.0.22, paged, half O,
2-24 KV units, S_q 2-16, a 128-key window: 320 train cells, 0.32-0.76; windows of 256 / 1024 keys, pages of 16: a 160-cell
hold-out scored once, 0.51-0.62 geomean, worst 0.78) -> LEAD on cc 10.0 / 10.3. Over the whole cache the per-tensor FP8 sink graph splits
(``heuristics._split_points``; the combine folds the sink once), and where the proposed plan splits it leads at any batch
(studies sm100_fp8_sink_split_20261126 and sm100_fp8_sink_place_v2_20261126, B200 and B300, S_q 1-16, b 1-128, dense and
paged, cuDNN 9.24.0.43 and a newer build: 0.03-0.36 of the backend). An unsplit plan keeps the bound: a dense KV tail the
chooser leaves unsplit, or mode B's fallback knobs.
d128 ``s_q == 1`` still loses (1.48 dense, 1.88
paged geo) -> TRAIL, except the paged d128 decode class below. THD, MHA, d64 without a sink, a window off the d64 sink graph
and block-scaled O were not measured -> TRAIL, as do caches below 1k. FROST declines paged d256 today, so leading it
changes nothing. d512 MTP rows (``2 <= s_q <= 16`` under the bottom-right diagonal, dense unpadded E4M3 KV,
MLA-absorbed ``h_kv`` 1 and GQA 4-8; measured 2026-11-09 against cuDNN 9.30.0.2 on a B100, 456 cases, b 1-64, KV
256-128k): FROST 0.00-0.89 of the backend except one request of 8-32 query heads over a 256 / 1k cache (1.07-1.62)
-> LEAD outside that floor (``SM100_FP8_D512_MTP_FLOOR_*``). A 48-cell random hold-out and a 64-cell B300 (cc 10.3)
set around the floor were never behind the default; every B300 loss (1.07-1.76) sits inside the floor. Paged d512
(dense Q over E4M3 page pools with per-request lengths, native since #2372; 2026-11-10, B100, cuDNN 9.30.0.2, 264
cases + a 48-cell hold-out with uneven lengths): the same floor holds (its only losses 1.50, b1 16/1 KV 1k q 8 / 16;
elsewhere 0.003-0.82), and the one mask-free row has no backend plan -> LEAD. Padded dense, mask-free MTP, windowed
and MHA d512 MTP were not measured -> TRAIL.
Decode classes the rules above trailed (``_sm100_fp8_decode_gap``; study sm100_fp8_decode_gaps_20261118, B200 + B300, cuDNN
9.24.0.43 and 9.30.0.8, 2896 train + 252 holdout cells, page 16, GQA 2-16, KV 1k-128k): the kernels pack the GQA group only when
it is a power of two, and the regimes split there (packed 0.11-0.46 of the backend, unpacked near parity up to 1.26-1.89).
Paged d64 without a sink (S_q 1-16, full cache or windowed), windowed paged d256 and dense d192 x 128 lead when packed; its
windowed sink twin leads from 1616 KV tokens in flight. Unpacked, windowed d64 MTP / verify leads up to 72k keys; on cc 10.0 only
(B300 or GB300 failed), windowed d128 up to S_q 12 and the d192 sink twin from 1059 tokens. The other unpacked classes trail
(holdout up to 1.15-1.90). Study sm100_fp8_decode_v3_20261122 adds the paged spec-decode (S_q 2-16) classes: windowed d128 packed
leads from 1048 KV tokens in flight (below it, a few units over a short window lose on GB200 / GB300 hardware, which B200 and B300
do not reproduce, so the floor was selected against those nightlies); paged d192 x 128 leads packed; its windowed sink twin leads
packed from 24 KV units and, on cc 10.0 only, unpacked from 6464 tokens. Study sm103_fp8_d128_win_unpacked_20261122 gives cc 10.3
its own windowed d128 unpacked rule, from 12 KV units (b * h_kv), fit on B300 and selected against GB300 for the same reason as the
packed floor. cuDNN 9.24 builds no FP8 plan for dense or paged d192 x
128 or paged d256, so there FROST is the only plan either way.
Paged d128 decode with an E4M3, BF16 or FP16 O at ``s_q == 1`` (``_sm100_fp8_paged_d128_decode_leads``; study
sm100_fp8_paged_d128_decode_20261205, B200 and B300, CUDA-graph replay, GQA 2-16, b 1-128, KV 1k-128k, pages 16 / 32 / 64, equal
and uneven lengths; every group packed): ``s_q`` 2-16 FROST runs at 0.02-0.76 of the backend's time on both parts and leads through
the decode rule above. ``s_q == 1`` was refit in study sm100_fp8_paged_d128_q1_refit_20261207 (B200 1000 W and B300 1100 W, cuDNN
9.24.0.43 and 9.30.0.22, ABBA replay, 3789 cells per part with each O dtype, 2385 of them a dense grid of 64-144 KV units over
2k-12k caches; criterion: no led cell more than 5% slower than the backend on either version). Each (cc, O dtype) leads up to a cap
on KV units (b * h_kv): past it, more units over a short or intermediate cache lose to the backend's decode plan by up to 1.11. On
cc 10.3 one partly filled wave of CTAs (0.7-1.0 of the SMs) over a cache below 4k loses, and a half O also trails below 32 units
over a cache below 16k. FP16 and BF16 O time the same (geomean 1.00), so FP16 takes the BF16 box. Fresh holdout (288 cells per part):
led cells run at 0.76 / 0.67 (B200 E4M3 / half) and 0.81 / 0.81 (B300) of the backend's time, worst 1.01.
A cc 10.0 half-O group of 16 over at most 32k keys leads past its unit cap: sixteen live swap-AB columns hold the whole group (fresh B200 holdout
0.84 / 0.93 of 9.30 / 9.24 geomean, worst 1.10 at 160 units over 20k keys).
On cuDNN 9.24 ``backend_guard`` keeps ``eng3`` off this graph with a BF16 O (``_fp8_paged_sq1_bf16_o_engine_guard``).
Half O (``_fp8_decode_dtypes``): the decode classes above take a BF16 or FP16 O (what serving callers bind over an E4M3 cache)
with the verdict of the same graph with E4M3 O; the body is the same and only the epilogue store differs. The paged d128 ``s_q == 1``
class above is the exception: its bound is per O dtype. Study
deca_fp8_decode_half_o_20261207 (B200 1000 W, B300 1100 W and the cc 10.7 part, cuDNN 9.24.0.43 and 9.30.0.22, 216 paged cells
per board and version, pages of 16-64 keys: d128 GQA 4 / 8 at S_q 1-4, d64 with a sink, full cache or a 128-key window, b 1-256, KV 2k-32k;
the backend plan and FROST timed in one process): where the rules lead, FROST runs 0.09-0.16 of the backend (geomean per class,
worst 0.44) on B200 / B300 and 0.15-0.32 (worst 0.81) on cc 10.7, never slower; max |O - fp32 reference| 0.007 against the
backend's 0.053. MXFP8 keeps its own rules.
Short prefill (s_q 17-512, s_kv 64-8192, b 1/8; GPU replay and eager back-to-back submission): FROST
submits in ~16-18 us against the backend's ~13 us, so a single-wave launch with a cache below 1k is
host-bound and loses eager 1.03-1.37 while winning GPU time; d512 with >= 32 query heads wins both at
every cache (0.20-0.73 GPU), d512 with 8 heads loses GPU 1.04-1.11 at a 128 cache. Chunks: d192 at 128
Q tiles loses 1.19-1.72 (16-64 tiles win 0.34-0.90); d128 at 64-512 tiles wins 0.21-0.68 while
``s_q <= 128``, and <= 128 tiles win 0.19-0.93 at any ``s_q``. A mask-free graph whose S_kv is off the
KV tile runs the KV-tail-mask path (no split-KV): it leads only from ``Q tiles * s_kv >= 2**21``
(0.41-0.89 above, up to 5.6x eager / 1.36 GPU below; bound fitted on the 72-case random hold-out that
found it, when the path also cost ~68 us per eager submission). #1425 removed that host cost (16-17 us,
as tile-aligned graphs); the bound stays until split-KV rides the path and the hold-out is re-fit.

SM100 quantized windowed squares (``_sm100_quant_window_square_leads``; study sm100_quant_window_square_20261130, B200 at
1000 W, cuDNN 9.24.0.43, the training harness's forward): dense causal squares with a left window of 128-4096 keys,
S >= max(1000, 2 x window), per-tensor FP8 (E4M3 O) or MXFP8 (BF16 O), d64 / d128, h_q <= 128. The class is the row's own GQA
packing (MHA, whole group packed, unpacked). Fitted on 220 train cells, the shipped classes passed a 66-cell holdout at new heads
and windows, scored once:
- FP8 d64: packed GQA always (0.631, worst 0.990); unpacked up to a tile ceiling (0.729, worst 1.028); MHA up to a KV ceiling
  (0.902), past which a 4096 window lost 1.08;
- FP8 d128 packed GQA, from a cost floor (0.780);
- MXFP8 d64: GQA, which the row never packs, always (0.659); MHA from a cost floor (0.699);
- MXFP8 d128 packed GQA, from a tile floor (0.683, worst 1.010).

d128 MHA and unpacked d128 GQA failed (holdout worst 1.09-1.28) and keep the backend, as do squares without a window (0.96-1.05
on 9.24.0.43). On cc 10.3 the same rules were scored once on all 286 cells on a B300 (study sm103_quant_window_transfer_20261130):
every shipped class passed (0.645-0.734 of the default, worst 1.100), and the GB300 nightly's gpt-oss rows gate them. FP8 d64 MHA
failed that gate (1.012-1.023 against the nightly's backend) and leads on cc 10.0 only; MXFP8 d64 MHA passed it (0.907-0.921).

SM107 half uses the shared paged/nonpaged native THD split selectors and the
measured packed-GQA paged prefill contract. Selected native splits retain
priority. Dense graphs (no THD, paging, window or sink), measured 2026-10-08 on a gr100 board
(216 SMs) against public cuDNN 9.27.0.42, 620 cases (decode, chunked prefill, squares, d512
envelope, random hold-out); develop led none of them (mean regret 116%):
- ``2 <= s_q <= 16``: every flavor leads. d192/d256/d512 0.04-0.75 (the backend runs these 2-10x slower);
  d64/d128 0.02-0.93 on the shared decode tile (#1484; re-measured 2026-10-09, 144 cases, causal and mask-free,
  s_q 2-16, 1-512 KV units, 2k-128k KV), where the 2026-10-08 sweep on the Rubin body had 64+ units losing.
- prefill: d512 and its envelope lead (0.08-0.67); chunks of <= 128 Q tiles from a 4k cache lead
  (d64-d256, 0.04-1.00); a causal d64/d128 graph whose decode-tile launch fits one wave leads, with or
  without a sink (_d128_one_decode_tile_wave, shared with SM100; issue #1518). Other squares and wider chunks are
  mixed (up to 1.98x) -> TRAIL. Over the 386-case 2026-10-09 d64/d128 set the mean regret is 1.8%
  (develop placement 179.5%), with no lead slower than 1.03x warm or cold.
- ``s_q == 1`` keeps the backend on DENSE caches (d64/d128/d256/d512 1.6-25x; d192 mixed; the d256 cells ran the
  prefill body, before the Rubin decode tile) -- the PAGED d256 decode-tile band below is the exception, and so is
  d512 / MLA-absorbed D576 x 512 GQA / MQA from a 2k cache now that the row packs the group, d512 for power-of-two groups only
  (study sm107_d512_dense_q1_20261225, Rubin GR100, cuDNN 9.30.0.32, attention_inference generation graph: nightly MQA rows
  0.10-0.44 of eng8; a first 40-cell holdout lost 1.19-1.20x at d512 G12 only; fresh seeded holdout, b 1-128, KV 2k-131k, ~20%
  f16, scored once: d512 30 cells geomean 0.500 / worst 0.745, D576 G6-128 26 cells geomean 0.291 / worst 0.977).
New mean regret 3.2%, no lead slower than 1.03x warm or cold. The board's timing is noisy for the
first arm measured (FROST), which biases these ratios against FROST. The per-tensor FP8
Rubin row has its own arm ("SM107 per-tensor FP8 row" below).

- dense d128 half (the d64 envelope included) decode / verify WITH an attention sink, bottom-right
  causal ``1 <= s_q <= 16`` or mask-free ``s_q == 1``, GQA 4 / 8 / 16, ``b * h_kv >= 32`` units, caches
  1k-16k, no window / right band / pre-folded scale (issue #1472; 216-SM cc 10.7, cuDNN 9.26.0.51 and
  9.27.0.28, CUDA-graph replay, kernel time, 2026-10-08): the row's default -- the packed decode tile,
  or the packed cga2 prefill body once ``s_q * G > 128`` -- runs 0.06-0.42 of the backend's default plan
  on every multi-token cell of the 150-cell family (b 8 / 32 / 128 x 64/8, 64/4 x q 1 / 4 / 8 / 16 x
  KV 1k / 2k / 4k / 8k / 16k), 0.06-0.30 on the 54 multi-token cells of the 90-cell grid (b 32 / 64 /
  128 x 64/8, 64/4, 32/8 x q 1 / 4 / 8 / 16 x KV 2k / 8k; 32/8 at 0.23-0.30) and 0.06-0.21 on the 36
  multi-token cells of the 9.27 twin (b 32 / 128 x 64/8, 64/4 x q 1 / 4 / 8 / 16 x KV 2k / 8k / 16k;
  the issue's two cells 0.13 and 0.07 on both libraries); the review-fix pass over the band's corners (9.26.0.51, 2026-10-08, another lane's functional run sharing the
  GPU; ratios against the backend's default plan): the head-dim envelope WITHOUT a window -- d64 64/8 at b 8 / 32 /
  128 x q 1 / 4 / 8 x KV 2k / 4k 0.06-0.11 (an f16 twin 0.09; the mask-free q = 1 cell FROST-only), d96 (b8 64/8 q4
  KV 4k, b32 64/4 q16 KV 2k, b32 64/8 q8 KV 8k) 0.10-0.22 -- the 32-unit bound at G = 4 (32/8 b4, 16/4 b8, 4/1 b32,
  8/2 b16; q 4 / 8; KV 1k-8k) 0.26-0.62 and at G = 8 / 16 there (32/4 b8 q8 0.19; 128/8 b4 q = 1 FROST-only), and
  the band's f16 / Stats / padded twins at its corners (b8 64/4 q16 KV 1k 0.20 / 0.20 / 0.54; b128 64/8 q8 KV 16k
  0.13 / 0.13; b128 64/8 q8 KV 8k padded 0.13; b32 64/4 q16 KV 4k Stats + padded 0.27; b8 64/8 q4 KV 4k f16 + Stats
  0.10; b32 32/8 q8 KV 8k f16 0.24; the b32 q = 1 f16 + Stats decode cell FROST-only) -- the three families above are
  bf16, Stats-free and unpadded, so these cells are the band's only measurements of those attributes; the backend declines ``s_q == 1`` with a sink,
  so the decode arm names the row's own default (8-695 us across the band). Outside the band (sliding
  window: GPT-OSS d64 SWA 0.45-0.68 but only two cells; GQA 2 / 32, MHA, partial groups, caches past
  16k, fewer units) the backend keeps the lead until measured.

- PAGED dense-Q d256 half decode, ``s_q == 1``, on the Rubin d256 decode tile (``sm107/d256_f16_swap_ab/kernel.py``: the whole GQA group
  packed into one 16-row Q tile per (batch, KV head) unit, ``engines.d256_decode_tile_selected``) -- FlashInfer's cuDNN decode graph
  shape: a 4-D dense Q, a page pool with the padding mask (per-request KV lengths), no causal mask / window / sink / Stats, the KV
  declared as ``paged_attention_max_seq_len_kv``; the pool as FlashInfer's benchmark strides it -- ``[pages, H_kv, page, D]`` dims
  with the token-major in-page layout (head stride ``D``, token stride ``H_kv x D``); the head-major pool (each head's page
  contiguous, vLLM's ``[blocks, 2, H_kv, block, D]``, the same bytes per page in a friendlier order) measured 2026-10-14 on the 24/2 core geometry with the same protocol on an EXCLUSIVE GPU of the same 212-SM cc 10.7 class (lock 2376 sampled: busy median 2364; cuDNN 9.27.0 build 9.27.0.21; b 1-128 x declared KV 1k-128k at page 16 bf16, 48 cells x 2 regimes): the tile 0.36-0.92 of the backend on EVERY in-band cell in both regimes (32 cells per regime, all quotable; medians 0.45 replay / 0.45 eager), the out-of-band cells mixed 0.73-2.00 as in the token-major band -- so both in-page layouts
  are admitted and the arm reads no pool stride. Measured 2026-10-13 on an EXCLUSIVE GPU of the 212-SM cc 10.7 perf class (SM clock
  locked at 2376 MHz and SAMPLED: busy median 2364), cudnn-frontend 1.32.0 (the develop tree carrying #1543's tile and route, plus
  the serving integration commits), cuDNN 9.27.0 build 9.27.0.21 (the pre-release build the harness loads),
  CuTeDSL 4.8.0, FlashInfer's ``bench_gpu_time`` (CUPTI kernel time, L2 flushed per iteration), the backend's default plan and the
  first FROST plan each PINNED by name on the SAME graph, 3 rounds x 100 iterations per regime with the arm order shuffled, a second
  backend arm as the control pair (within 1 % or the cell is not quoted), CUDA-graph replay AND eager back-to-back submission; seven
  geometries (24/2, 32/2, 16/4, 24/4, 8/1, 12/1, 16/1 = groups 12, 16, 4, 6, 8, 12, 16) x b 1-128 x declared KV 1k / 2k / 4k / 8k /
  32k / 128k at page 16 bf16, page 32 / 64 at 24/2, one f16 twin per geometry. The tile leads the backend on EVERY quotable cell with
  ``units = b * h_kv >= 4`` and ``units * KV >= 2**16`` tokens in flight: 0.43-0.90 eager and 0.43-0.81 under replay over the 289
  (cell, regime) pairs per regime, 0.59-0.90 / 0.67-0.81 on the frontier cells (64 x 1k, 32 x 2k, 16 x 4k, 8 x 8k), page 32 / 64
  0.43-0.85, the f16 twins 0.46-0.57, 0.53-0.63 at the 512-unit edge. One step below (2**15 tokens in flight: 32 x 1k, 16 x 2k, 8 x
  4k, 4 x 8k, 1 x 32k) the cells are MIXED, 0.78-1.79, and 12 of them are launch-bound and unverifiable, so the band starts
  at 2**16 (replay alone also led at 16 x 2k, 0.82-0.85 with three geometries unverifiable, and at 8 x 4k, 0.89-0.95: not admitted);
  fewer than 4 units lost up to 1.79x below the 128k endpoint on that tree, where 1-2 units led 0.75-0.83 in one column. Re-measured
  on FE 9bdf9a8ab (study rubin_paged_d256_small_units_20261117: a Rubin test node, cuDNN 9.30.0.4, the nightly harness legs timed
  as back-to-back GPU time; groups 4 / 6 / 8 / 12 / 16, pages 16 / 32 / 64), 1-3 units lead on all 88 train cells from 4k declared KV
  (0.35-0.88) and on a fresh seeded 32-cell holdout scored once (0.37-0.69, geomean 0.55). The same tree re-measured the 2**15 step
  (study rubin_paged_d256_band_floor_20261117, 75 train cells at 4-48 units x 1k-16k declared KV): it separates on declared KV and
  units, not tokens in flight. Any unit count leads from 4k declared KV (4-16 units 0.61-0.89), 32+ units lead at 1k-2k
  (0.83-0.96), and 4-16 units at <= 2k lose 1.15-1.69. A fresh seeded 32-cell holdout scored once moved 11 cells, 0.62-0.89
  (geomean 0.75), none slower. So the tile leads from ``SM107_PAGED_D256_DECODE_MIN_KV`` declared KV or from
  ``SM107_PAGED_D256_DECODE_WIDE_UNITS`` units, and the 2**16 band stays in between; above 512
  units and past 128k declared KV: unmeasured. A further band of the SAME measurement (2026-10-13, the same board, method and
  arms) LEADs by default too, where the tile is strictly faster than the backend's default plan with margin in BOTH regimes;
  FE's placement is a verdict against the backend's plan, and what the consumer's other kernels do is the consumer's routing:
  -- group 32 on its measured geometry 64/2 (the 32-column tile in ONE unit, ``s_q == 1``; a 32/1 graph is the same group but was
  not measured and trails): the tile 0.27-0.79 of the backend on every quotable cell with
  ``4 <= units <= 256`` and ``units * KV >= 2**17`` tokens in flight (28 cells x 2 regimes, all quotable; ``SM107_PAGED_D256_G32_*``);
  one step below (2**16) the 8 x 8k eager cell sits at parity (1.00) and 16 x 4k / 32 x 2k eager are unverifiable, so the band
  starts at 2**17 (the 2**15 / 2**16 cells that led -- 32 x 1k 0.64 / 0.58, 16 x 2k 0.68 / 0.68, 64 x 1k 0.54 / 0.79 -- are not
  admitted; 2 units led only at the 128k endpoint, 0.67, not admitted); the f16 twin (32 x 8k, 0.38 both regimes) measured inside the
  band; page 16 only -- page 32 / 64 were measured on 24/2, not on 64/2. The tile trails FlashInfer's fa2 kernel on part of this band (7-9 % at the medians),
  which does not change the verdict against the backend.
  The MTP rows (``2 <= s_q <= 4`` under the bottom-right diagonal FlashInfer's decode graph declares) are the generated table's,
  d64-d576 (study ``sm107_paged_mtp_20261110`` in ``placement_table``). On 24/2 and 32/2 the tile trails fa2 by 6 % (q = 2) and
  21-22 % (q = 3 / 4) at the medians -- the kernel gap in SUPPORT_MATRIX_TRACKER.md's gaps table, the consumer's routing question.
  Stats, a sink, a causal mask or window at ``s_q == 1`` (the diagonal is the MTP rows' shape, not the single-token one), page 128, a
  dense (unpaged) d256 cache (measured against the prefill body only, above), THD queries, the fused gate and a paged decode WITHOUT
  per-request KV lengths (no padding mask: every band cell carried one) were not measured -> TRAIL.

SM107 MXFP8 row (``sdpa_fwd_prefill_sm107_mxfp8``, offered by default since 2026-10): LEAD on exact
cc 10.7 for every graph the row admits (D64 trails without Amax_O, below) -- dense BSHD, exact d64 / d128 / d192x128 / d256 / d512, E4M3 / E5M2
in, half / FP8 / block-scaled O, every mask, sink, Stats on or off, ``s_q >= 1`` on the prefill bodies.
A ranking hold, not a per-shard timing fit. Admission of the backend's cc 10.7 MXFP8 plans is decided
elsewhere: ``backend_guard`` keeps the backend out of single-query graphs without a sink token
(``SQ1_MXFP8_PLANNING_CRASH_FIXED_IN``); its d256 and d512 plans are offered but do not build on either engine
(NVRTC ``CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED``, 9.26.0.51 and 9.27.0.28), so this row is those flavors'
only provider; its Amax_O (``BACKEND_AMAX_O_ISSUE`` in test/python/sdpa/fp8.py, observed 9.26.0.51) has no guard
yet, an open admission item. Measured 2026-10-08 on a 216-SM cc 10.7 board
(cuDNN 9.26.0.51; every plan of the flag-less [A, FALLBACK] list on a fresh graph,
CUDA-graph replay, 7 interleaved rounds of 50 replays after an L2 flush, SM clock 2364-2424 MHz unless
noted, median us; the harness numerics checks passed on every FROST plan and on every backend plan except
where Amax_O is named):
  B2 H8/2 S4096 d128 dense, bf16 O ........ FROST 49.6 vs eng16 49.0 (1.01x)
  B2 H8/2 S4096 d128 causal ............... FROST 37.6 (LPT_L2; LPT 35.6) vs eng16 30.0 (1.25x)
  B2 H8/2 S4096 d128 Stats, e4m3 O ........ FROST 52.2 vs eng16 50.5 (1.03x)
  B2 H8/2 S4096 d192x128 causal, sink ..... FROST 38.2 vs eng16 31.1 (1.23x)
  B1 H16/4 S8192 d256 causal .............. FROST 125.0; neither backend plan builds
  B2 H8/8 S4096 d512 dense ................ FROST 92.1; neither backend plan builds
  B4 H8/2 S_q 1 KV2048 d128 ............... FROST 16.1; the backend is not consulted (backend_guard)
  B4 H8/2 S_q 1 KV2048 d128, sink ......... FROST 16.0 vs eng3 20.0 (0.80x; eng3 reports Amax_O = 0), eng16 16.8
  B64 H8/2 S_q 1 KV4096 d128, sink ........ FROST 113.3 vs eng3 81.5 / eng16 70.1 (1.39x / 1.62x)
  B128 H32/8 S_q 1 KV2048 d128, sink ...... FROST 766.8 vs eng3 423.3 / eng16 375.8 (1.81x; board at 2256 MHz and falling)
  B64 H8/2 S_q 8 KV4096 d128 .............. FROST 114.2 vs eng3 81.6 / eng16 69.9 (1.40x / 1.63x)
  B64 H8/2 S_q 8 KV4096 d128 causal-BR, sink  FROST 129.3 (NATURAL 122.5) vs eng16 91.7 (1.41x)
Prefill shapes sit at parity to 1.25x of the backend's pick; decode-shaped graphs (S_q <= 8 at large batch)
run the row's 512-row 2-CTA prefill tile with 1..8 live rows and trail the backend's decode-shaped engines
by 1.4-1.8x where those plan at all (with a sink token; without one ``backend_guard`` keeps the backend out). The
lead is held there unchanged until a study times it: the gap is a
kernel follow-up -- an MXFP8 decode tile for cc 10.7, recorded in SUPPORT_MATRIX_TRACKER.md's gaps table
-- not a backend-relative placement rule. Devices other than exact cc 10.7 (10.8-11.9 are in the row's
arch range) TRAIL until measured.

SM107 per-tensor FP8 row (``sdpa_fwd_prefill_sm107_fp8``, offered by default since 2026-10-16): LEAD on exact
cc 10.7 at exact d256 / d512, dense, E4M3, causal (top-left or bottom-right) or mask-free, Stats on or off; TRAIL
for one KV tile with at most 8 Q tiles, for d192, for d128 outside the chunk arm below, and for every feature the A/B did not cover (THD, paged
KV, padding mask, window, right band, sink, block-scaled O, fused gate, E5M2), except paged decode, dense d64
sink decode and dense d192 x 128 verify below. Measured 2026-10-16 on a 216-SM
cc 10.7 board, cuDNN 9.27.0.42 GA, ab.py (same graph, Amax_S virtual), CUDA-graph replay, two rounds with the
arm order swapped, warm and cold L2; FROST time over backend time on the led graphs:
  d256: 0.24-0.96 (75 cases), hold-out 0.16-0.84 (12); eager, S_kv < 1024: 0.45-0.96 (35)
  d512: 0.13-0.81 (75 cases), hold-out 0.17-0.73 (13); eager, S_kv < 1024: 0.31-0.80 (35)
  trailed, one KV tile with <= 8 Q tiles (13 cases): 0.82-0.98, except d512 b1 8/1 q32 kv128 mask-free 1.07-1.11
  d128: squares 1.08-1.09 (median, tails to 1.58), chunks 0.82-0.87 (tails to 1.25); d192: 0.88-1.14, tails to 1.88
  s_q == 1, mask-free, KV 8k / 128k: the backend builds no plan (NVRTC compile failure) at d128 / d192 / d256 / d512
Mean regret against the faster provider on d256 / d512: 67-152 % (backend only) -> 0-1.3 %, no lead slower than
1.03x warm or cold. The hold-out set was visible when the head-dim split was chosen; the KV-tile floor was fitted
on the other sets.

Paged D512 decode / MTP (dense Q over E4M3 page pools with per-request lengths, native since #2374; GQA / MLA-absorbed,
one mask-free row or s_q 2-16 under the bottom-right diagonal; 2026-11-10, 208-SM, cuDNN 9.30.0.2, 264 cases b 1-128,
KV 1k-64k, page 16 / 64, plus a 48-cell hold-out with uneven lengths): FROST 0.001-0.89 of the backend at s_q 2-16,
and the backend has no plan for one row -> LEAD; the hold-out never fell behind the default.

Paged d64 / d128 / d256 decode / MTP (``_fp8_paged_decode``, studies f5h_paged_fp8kv_place_20261130 and
f5h2_rubin_fp8_mtp_units_20261201, numbers in the PRs): d256 LEADs; d64 LEADs where the row packs a GQA group whole; d128 LEADs
packed at s_q > 1, and at S_q 1 for groups up to ``SM107_FP8_PAGED_D128_MAX_GROUP`` at any cache length and unit count (study
sm107_fp8_paged_d128_place_20261222: the swap-AB tiles by packed rows against eng18 on cuDNN 9.30, every FlashInfer cell the
earlier unit, group and short-cache bounds kept on the backend; FROST was faster on each); the 9.24 backend builds no plan for
these graphs, so FROST runs them either way.
MHA and unpacked d64 / d128 groups keep the backend. A sink takes the same d64 / d128 verdicts (study
f5h3_rubin_fp8_sink_decode_20261201); d256 / d512 sinks keep the backend. A BF16 or FP16 O takes the E4M3-O verdict (SM100
per-tensor FP8 row, "Half O").

Dense d192 x 128 verify / MTP (mimo; study sm107_fp8_d192_decode_20261118, 2026-11-18, Rubin 2300 W, cuDNN 9.30.0.8, the
attention_inference generation graph, mean of 100 cold launches; 1075 train cells: b 1-128, S_q 1-16, KV 2k-128k, groups 4-16, full
cache or a 128 / 512-key window with a sink; 140 holdout cells at fresh head pairs, scored once): where the row packs the GQA group
whole, the full cache LEADs (holdout 0.102, worst 0.284) and a window with a sink LEADs from b * h_kv * keys >= 3208 (0.332, worst
0.698); the vr200 run-561 mimo rows move to 0.094 of the nightly default (10 rows, worst 0.316). Unpacked groups and S_q 1 keep
the rules above (the backend builds no S_q 1 plan here, so FROST runs those anyway). FROST's O against the backend's: relative
RMS <= 0.034, no NaN. Over E4M3 page pools (``_fp8_paged_decode``, E4M3 O: a half O was not timed) the full-cache verdict carries over (study
sm107_fp8_d192_paged_mtp_20261225, Rubin GR100, cuDNN 9.30.0.32: vr200 run-710 rows 0.03-0.09 of eng18) for power-of-two
groups from ``SM107_FP8_D192_PAGED_MIN_KV`` (fresh seeded 32-cell holdout, b 1-128, KV 2k-131k, pages 16-64, uneven lengths,
scored once: geomean 0.235, worst 0.744). A window with a sink keeps the backend there: the dense tokens floor lost up to 1.36x
on a 48-cell holdout (~20 us launches).

Dense d64 decode / MTP with a sink and no window (gpt-oss): s_q 2-4 LEAD; s_q == 1 LEAD from 32 KV units (b * h_kv). 2026-11-12,
208-SM, cuDNN 9.30.0.4, the attention_inference generation graph, back-to-back GPU time; 180 train cells (b 1-128, 64/8, 32/4,
8/1, KV 4k-128k) and a 36-cell seeded holdout scored once: s_q 2-4 0.11-1.03 (holdout 0.55 geomean, worst 0.88); s_q == 1 at
<= 16 units 1.03-1.18, from 32 units 0.13-0.65 (holdout worst 1.03). Those timings ran FROST unsplit. Over the whole cache the
per-tensor FP8 sink graph now splits (``heuristics._split_points``), and below 32 units the single query row leads where the
proposed plan splits (study sm107_fp8_sink_place_20261126, 2026-11-26, backend on a newer development build, mean of 100 cold
launches; a fresh seeded 48-cell holdout, b * h_kv < 32, KV 4k-128k: the 33 changed cells ran 0.055-0.186 of the backend, geomean
0.119; O against the backend's within 0.037 relative RMS and one E4M3 step). An unsplit plan keeps the bound: a dense KV tail the
chooser leaves unsplit, or mode B's fallback knobs. A window of 128 keys won the on-tile train lattice
(0.10-1.00) but lost 1.10-1.34x on off-tile holdout KV at b 2-24. Every loss there had fewer than 32 units or a group FROST
cannot pack whole (5, 6), so a window of at most ``SM107_FP8_D64_SINK_MAX_WINDOW`` keys leads when the group is a power of two
and b * h_kv >= 32. Study rubin_fp8_swa_20261117 (2026-11-17, cuDNN 9.30.0.4, FE 9bdf9a8ab, same harness and timing) fixed that
rule before timing a fresh seeded 56-cell holdout (groups 2-16 and 3 / 5 / 6 / 12, b 1-128, off-tile KV 3k-128k, windows 64 /
128): the 24 changed cells ran 0.09-0.86 of the default (geomean 0.35), none slower. The vr200 nightly's gpt-oss SWA cells
(b 128) had run the backend 3.5-11x slower.

d128 chunks (2026-10-22, same board and harness): LEAD when the GQA group is a power of two (the Q tile packs it) and
either bottom-right causal with s_q <= 512 and S_kv >= 8192, or S_kv >= 4096 and S_kv >= 64 s_q; or mask-free with
s_q <= 128 and S_kv on the KV tile. The backend's bottom-right causal plan does not split KV at short s_q
(issue #1788): q16 kv128k runs 737 us at 8/1 and at 64/8, against 29 / 101 us on FROST. Fitted on a 184-case grid
(s_q 16-2048, S_kv 1k-128k, 8/1, 64/8, 32/4 b4, 8/1 b8), then checked on random hold-outs; each hold-out changed the
rule once:
  - hold-out 1 (60): mask-free off the KV tile cannot split (2-5x slower) -> on-tile only; at s_q > 512 FROST's
    512-row cluster doubles its waves before the backend's (b8 8/1 q576-768 kv13k: 1.76x at every split) -> s_q <= 512;
    the ratio arm got the 4096 floor (b2 40/8 q29 kv3246: 1.05x)
  - hold-out 2 (100): GQA groups 5 / 6 run unpacked and lose 1.3-1.75x at b > 1 -> power-of-two groups only
  - hold-out 3 (100, fresh, after freezing; groups 1-16 incl. 3 / 5 / 6 / 12): 30 led at 0.15-0.97, no lead-loss
Mean regret: fit 137.5 % -> 7.8 %, hold-out 3 78.4 % -> 23.4 %; led graphs on the grid 0.04-0.97.

Revision (2026-10-24). The s_q > 512 "wave cliff" was the heuristic, not the kernel. Past one 512-row Q tile the
unpacked plan pads every head's last tile (q576-768 1.28-1.87x), while PackGQA runs 0.85-0.96 at every S_q
(heuristics ``_sm107_fp8_dense_d128``: packed first). A candidate audit timed every legal plan:
  - packed GQA chunks at s_q 576-4096, S_kv 8k-32k: 0.78-0.94 -> causal cap 4096 for groups > 1
  - MHA cannot pack. b * h_q units past one wave of 2-SM clusters lose 1.24-1.77x (128-256 units); 96 units run
    0.90-0.97; mask-free MHA at 64-96 units loses 1.20 -> MHA leads only causal, s_q <= 512, b * h_q <= SMs / 2
Hold-out 4 (102 random cases, rule frozen and code deployed before measuring, every legal plan timed): 99 scored
(2 exceeded the 600 s per-case audit budget, 1 had no plan). 31 led at 0.10-0.91, no lead-loss; mean regret
34.4 % (previous rule) -> 29.7 %.

d512 sliding window (2026-10-24): the d512 arms of the SM100 / SM107 half, SM100 / SM107 per-tensor FP8 and SM90 half rows stop
trailing a dense causal window at exact d512 (``_d512_swa``: s_q >= 128, S_kv >= 1024, no sink / right band); each row's
existing d512 launch thresholds still apply after that gate (the SM100 half leads from S_kv >= 2048 or b * h_q * s_q >= 4096). The nightly
attention_training run had FROST at 0.25-0.61 of the backend on DeepSeek-V4's SWA-128 MQA core on every GPU while
every row trailed on the window. Re-measured with ab.py (CUDA-graph replay, warm and cold L2, cuDNN 9.27.0.42) over
36 graphs per dtype: MQA 64/1 and 128/1 at b2, 16/1 and GQA 32/4 at b1; top-left squares S = 1k / 4k / 16k at
window 128 / 512 / 4096; bottom-right chunks q128 / q2048 over a 32k cache at window 128:
  B200 bf16 0.24-0.57, per-tensor FP8 0.32-0.90; H100 bf16 0.18-0.75 (the SM90 row serves no FP8)
  Rubin (216 SMs; the SM107 half and per-tensor FP8 rows) bf16 0.33-0.97, FP8 0.40-0.73
FP8 agrees with the backend within rel-RMS 0.04 (E4M3 O), bf16 within 0.003.

Rubin bf16 THD prefill through FlashInfer's paths (page 16 / 64 and ragged, d64-d256) is placed by the generated table
(study ``sm107_thd_prefill_20261111``), which answers before the hand rules below; they still decide f16, bounded paged
declarations, sinks and the classes that study left without an entry. A paged MHA prefix the row splits is one of those
(``placement_table._sm107_paged_mha_split``, 2026-11-27): that study fit unsplit MHA at 16-128 heads, and its threshold
trailed split d128 prefixes FROST ran at 0.05-0.85 of the backend. Study paged_thd_mha_placement_20261127 (cuDNN 9.30.0.15,
208 SMs): a pre-registered 55-cell holdout came to 0.388 of the measured default over its 45 changed cells, worst 0.973.

Rubin paged bf16 d128 GQA prefill chunks (2026-10-24, ``_sm107_paged_gqa_prefill``): LEAD for GQA 4 / 8 at b 1-4,
128 < s_q <= 1024, S_kv 2k-32k, bottom-right causal, page 16, head-major in-page K. MHA and group 2 retain the
backend-first order. Long-prefix chunks (2026-10-27): GQA 4 / 8 / 16 also lead at 1024 < s_q <= 4096 with
6k <= S_kv <= 32k, the range of a frozen training grid (32/8, 32/4, 64/4; b 1 / 4) measured through FlashInfer's paged
wrapper in both process orders; a separately frozen 40-case holdout qualified the rule. Performance outcomes remain internal. Past one Q tile, ``paged_thd_split_choice`` allows a two-wave budget: the declared capacity
(b * max_q rows) can overstate the live work in a mixed-length batch. These remain graph-declaration policies;
neither rule reads device lengths. Validation uses the FlashInfer paged prefill wrapper with actual per-request
lengths, bounded and exact declarations, CUDA-graph replay of every offered candidate, both traversal orders,
and full FP64 O / LSE checks on cuDNN 9.27.0.42. A separate frozen 16-geometry holdout exercises Stats on and off.
Bounded (``shape_overrides``) chunks lead the same way, and GQA 4 / 8 / 16 also lead on full causal squares (either
alignment) with 768 <= S <= 8192, exact or bounded; a bounded square is judged on its declared capacity, which
FlashInfer's full prefill declares as Q = KV. Performance outcomes remain internal.

Rubin dense bf16 d128 chunks (2026-11-17, ``SM107_D128_CHUNKED_MAX_Q_TILES``): S_q < S_kv chunks from a 4k cache lead up to 256
launch tiles, against 128 for the other widths. Study sm107_dense_d128_chunk_tiles_20261117 (cuDNN 9.30.0.4, the inference
harness's context legs, groups 3-8, b 1-8, S_q 256-4096, KV 4k-128k) fitted the cap on 216 frozen cells: 256 tiles is the
largest feasible (24 changed at 0.800 of the backend, worst 0.999). Past it, S_q 256 chunks at b 4-8 over groups 3 / 5 / 6
lose 1.7-2.0x. A 66-cell holdout at fresh heads, scored once, came to 0.803 over its 8 changed cells (worst 1.008).
The wider cap holds from S_q 256, the study's smallest: an edge supplement at S_q 17-255 inside the new band (64 cells) came to
0.607 but lost 1.37x on a group-7 chunk at S_q 192, so shorter chunks keep 128 tiles.

SM100 paged bf16 d128 GQA prefill (2026-10-24, ``_sm100_paged_gqa_prefill``): GQA16 LEAD at b 1-4, 128 < effective Q
<= 4096, S_kv 2k-32k, causal (bottom-right chunks and top-left full squares), page 16, head-major in-page K. Once
paged SM100 lists the packed set first for GQA16, the FROST block's first plan (packed, LPT, unsplit cga2) runs
0.67-0.97 of the backend's engine 10 on 10 of 11 GQA16 shapes in a mixed-length paged sweep (one at parity, 1.01;
an engineering SM100 board, within-run ratios); the G8 control is at parity with that first plan and MHA (1.11) keeps
the backend. Bounded declarations (``shape_overrides``, FlashInfer's rounded capacities) also lead GQA 4 / 8. The gap
there is consistent with the backend working against the declared capacity while FROST runs the actual lengths; the
mechanism is not verified. Bounded paged holdouts run through FlashInfer's wrapper on a B200 found an offered packed
unsplit plan ahead of engine 10 on every bounded GQA 4 / 8 / 16 group; a separately frozen bounded holdout then saw
every changed default faster in both orders but one, which was neutral. Exact G4 / G8 with an exact total-Q
declaration and bounded MHA / group 2 showed no material gap and still trail; exact G4 / G8 prefixes up to S_q 2048 have
since been measured to lead (2026-11-17, below). FlashInfer's exact declarations leave
``max_total_seq_len_q`` unset (capacity b * max_q), so GQA 4 / 8 lead there too. Measured on cc 10.0, then
transferred to cc 10.3 with the full squares below.

SM100 paged bf16 d128 GQA prefixes (2026-11-12, ``_sm100_paged_d128_prefix``): on cc 10.0 / 10.3, FlashInfer's exact paged declaration
(no total-Q capacity) with S_q < S_kv LEADs at b 1-64, 1 <= S_q <= 2048 (1-15 below), S_kv to 131072, page 16 / 32 / 64 / 128, GQA 4 / 8 / 16, causal
bottom-right, head-major in-page K. Study sm100_paged_d128_prefill_20261112 (B200 1000 W, FlashInfer's paged wrapper, recorded
facts) timed 250 frozen cells at cuDNN 9.30.0.4 and 9.24.0.43: FROST's first plan (packed, unsplit cga2) ran 0.04-1.08 of the
backend's first plan on prefixes, while tiny squares (Q = KV = 16-128) trail 1.3-2.0x and keep their rules. The 150 prefix
cells whose default changes came to 0.62 (9.30) / 0.55 (9.24) of the measured default, worst 1.06; an 80-cell seeded holdout,
scored once per version, came to 0.68 / 0.62 on its 39 changed cells, worst 1.04. A B300 transfer over all 330 frozen cells came to 0.53
at both versions (223 changed cells, worst 1.09).
S_kv 65537-131072 (study sm100_paged_d128_prefix_kv131k_20261112, 120 train + 40 holdout cells on B200 and B300 at both
versions): the changed cells came to 0.66-0.83 of the measured default, worst 1.03.
Pages 32 and 128 (study sm100_paged_d128_prefix_pages_20261223, pre-registered; B200 1000 W / GB300, cuDNN 9.30.0.32, recorded
facts, THD Q with an exact total-Q declaration): of the sets (16, 64), (16, 32, 64) and (16, 32, 64, 128), 252 lattice cells (heads
32/8 / 64/8 / 32/4 / 64/4, S_q 16-1024, b 1-64, S_kv 4K-128K) chose the widest at 1.014 of the best measured plan (geomean; 1.782
before). A seeded holdout off the lattice (heads 40/8 / 48/8 / 24/4 / 16/2 / 64/16 / 28/4, b 2-48, S_q 24-640), scored once: its 67 changed
cells came to 0.421 of the measured default, worst 1.056.
A declared total-Q (2026-11-17; FlashInfer's CUDA-graph ``max_total_num_rows``, the inference harness's default) leads too.
Token-major (NHD) pools (2026-12-23): these three cc 10.0 / 10.3 rules and the paged d128 split choice admit NHD pools as well as
head-major ones (the full-square and GQA prefill rules need V in K's order; the prefix rule and split also take mixed pools,
measured on cc 10.3). FlashInfer's NHD cache had fallen to engine 8 / 10 on every d128 GQA prefix. B200 1000 W, cuDNN
9.30.0.32, FlashInfer's paged wrapper, CUDA-graph replay, 140 NHD cells over eight models (two runs per arm, ABBA across GPUs):
46 changed cells ran 0.44 of the measured default (gm; 0.04-0.98) and 1.00 of the HND twin (0.88-1.04); no head-major plan
changed.
Study sm100_paged_d128_prefix_declq_20261117 timed the harness's exact declaration (the sum of the chunk lengths) through its
cuDNN legs at cuDNN 9.24.0.43, where the backend's engine 8 ran 3.6-5.1x FROST's first plan at b 4-16, S_q 64-128. A fit of
"lead when S_q <= T" on 200 frozen B200 cells chose the whole range (121 changed cells at 0.616 of the measured default, worst
1.009). A 64-cell holdout at fresh heads, scored once, came to 0.619 over its 36 changed cells (worst 1.017; each group 4 /
8 / 16 exercised), and a B300 transfer over all 264 cells to 0.580 over 157 (worst 1.057).
Declared S_q 1-15 (study sm100_paged_short_declared_q_20261211): an exact paged THD declaration below 16 matched no lead
(this prefix rule and the paged split choosers started at 8 / 16), so it fell to TRAIL and the backend's engine 8 / 10 ran
it (e.g. B200 32/8 d128 b4 KV 64K S_q 8: 1354 us vs 176 us for FROST at a declared 16). The four floors now start at 1 on
cc 10.0 / 10.3 (Rubin keeps 16), for THD Q only and, in the prefix rule, S_kv >= 2048 (dense Q, e.g. Q = 1 decode, keeps its
own placement). FlashInfer's paged wrapper, recorded facts, bf16 causal HND page 16, cuDNN 9.30 nightly,
B200 / B300 1000 W / 1100 W: 288 lattice cells (d64 / d128 / d256, groups 1 / 3 / 4 / 5 / 8 / 16, S_q 1 / 3 / 8 / 15,
b 1-16, S_kv 4096-65552) and a 72-cell seeded holdout off the lattice (groups 2 / 6 / 8 / 16 at fresh head counts, S_q 2-14, b 2-12,
S_kv 3000-100000). The 208 train cells whose default changed (backend -> FROST) came to 0.102 / 0.098 of the backend
(geomean B200 / B300, worst 0.762 / 0.786); the holdout's 59 changed cells, scored once, to 0.127 / 0.122 (worst 0.678 /
0.586). Graphs no prefix or split lead covers keep the backend: d128 group 16, d128 MHA at S_q 1.
Groups 3 / 5 / 6 / 7 (study gqa356_nonpow2_paged_20261222): the paged split, multi-Q and lookahead bodies pack a group the
128-row tile does not divide whole (``128 // G`` tokens per tile, dead tail rows), so the split choosers and this prefix rule
(groups 3-7 up to S_q 128; at S_q 1 the paged d128 split is not offered) take them. FlashInfer's exact paged declaration, B200 1000 W, cuDNN
9.30.0.32: 360 lattice cells (d64 / d128 / d256, heads 24/8, 40/8, 48/8, 56/8, 12/2, 32/8 control, S_q 1-64, b 1-16) came to
7.7-10.9x (d64), 4.6-5.9x (d128) and 4.8-6.6x (d256) faster than develop by group geomean, the G4 control flat; a GB300
transfer to 3.5-9.9x. 120 d128 prefix cells (S_q 1-2048, b 1-64): groups 3-7 2.1-2.3x faster than develop by geomean; at S_q
128, b >= 4 packed multi-Q ran 1.3-1.9x faster than the backend. Past one tile (S_q 512, 2048) packed multi-Q ran 0.97-1.29x the
backend's time, so those trail. A 270-cell holdout at fresh head pairs (36/12, 20/4, 30/5, 28/4, 60/10, 16/4 control; S_q 1-1000,
b 2-32), scored once: the 139 changed cells came to 0.213 of develop's time (geomean), worst 1.045.
One packed Q tile (study sm100_paged_d128_mtp_heads_20261229, ``heuristics.SM100_PAGED_D128_ONE_TILE_*``): a THD graph whose
packed group fits one 128-row tile (S_q x G <= 128, MTP verify and short prefixes) splits at 1-256 query heads (the split had
kept its first study's 4-64, so h_q 3 or 80-240 ran the unsplit multi-Q tile), and the split takes S_kv to 262144. Past 131072
only a split candidate leads (``_place_sm100_f16``'s split check); this prefix rule keeps 131072, so an unsplit candidate there
(partials past the workspace budget, more than 256 query heads, or the fallback plan) keeps the backend.
B200 1000 W, 200 pre-registered cells (h_q 1-256, groups 1-16, b 1-64, S_q 1-32, S_kv 2048-262144, both declarations): the 139
changed cells ran 0.182 of develop's time on cuDNN 9.30.0.39 and 9.24.0.43 alike (geomean, worst 0.772, none slower); a 64-cell
holdout scored once, 0.147 over 58 changed cells (worst 0.659); 62 witnesses at page 128, b 60-512 and the partials-budget edge,
0.122 / 0.124 over 29 changed cells (worst 0.643). GB300: train 0.195, holdout 0.159, witnesses 0.118 / 0.120 (worst 0.915),
none slower on either tier. Past one packed tile nothing changed.

MHA and group 2 (study sm100_paged_d128_mha_q1_split_20261230): a one-tile MHA prefix splits like a packed group, up to
b 512 within the partials budget and, on a cache of at least ``heuristics.SM100_PAGED_D128_MHA_WAVE_SPLIT_MIN_KV`` keys, past one
wave of units; it leads through the split check. A single-row paged decode with MHA or group 2 (``_sm100_paged_d128_q1``) that no
table entry decides leads on its split candidates. No rule took either before, so they fell to the backend's engine 8 / 10.
B200 1000 W / GB300 1400 W, cuDNN 9.30.0.39 and 9.24.0.43 alike, 190 pre-registered cells and a 64-cell holdout: the MHA split
ran 0.64 / 0.61 of develop's time on train (geomean, worst 0.85) and 0.63 / 0.60 on holdout; MHA / group-2 decode 0.28 / 0.26 on
train (worst 1.10) and 0.41 / 0.24 on holdout (worst 0.85). Past one wave on a cache below 4096 keys the split lost to the
backend (1.33-1.47x on h1 b256 S_q 8) and stays unsplit.

Generated trees (study sm100_paged_d128_tree_20261229, ``benchmark/placement_gen/tree``): on cc 10.0 / 10.3, placement_table
answers paged d128 GQA causal prefill (and cc 10.3 single-row decode) with THD Q before these rules, so the rules here decide
only padded Q and the MTP phase (S_q 2-4). The THD-only cc 10.0 long-prefix extension (S_q 2049-4096) and packed full-prefill
lead (#1809) went with it.

SM100 paged bf16 d128 full squares (2026-10-25, ``_sm100_paged_full_square``): Q = KV per graph (full paged prefill),
b 1-4, page 16, head-major in-page K, causal, no window / sink: GQA 4 / 8 / 16 lead for 1024 <= S <= 8192. A
legal-pool sweep over mixed-length full prefills found FROST's first plan ahead of engine 10 on these shapes, and a
separately frozen holdout confirmed every GQA case in the box. MHA and group 2 keep the backend: an MHA holdout case at
S = 2048 lost and group 2 was not covered.
Both boxes hold on cc 10.3 (study sm103_paged_d128_prefill_transfer_20261031: B300, cuDNN 9.28.0.38, 44 seeded in-box
cases through the inference harness's paged context phase, exact and undeclared Q totals; nothing refit). With cc 10.3
admitted, the default dispatch ran 0.47-0.60 of the backend's time on the 18 full squares, 0.60-0.95 on the 16 GQA16
chunks and 0.79-0.95 on the 10 undeclared GQA 4 / 8 chunks. No case was slower than develop's default. The squares'
margin is the backend's: its engine 10 is slow at lengths off the 128 tile, and four on-tile probe squares ran 0.86-0.92.
Mixed-length full squares (study sm100_paged_full_prefill_20261112: FlashInfer's exact paged declaration, each request
Q = KV under the declared S, 160 train cells on B200 at cuDNN 9.24 and 9.30): d128 GQA 4 / 8 lead to b 32, S 512-16384,
pages 16 / 64 (FROST / backend 0.63-0.92 on 9.24, 0.71-0.995 on 9.30); d256 MHA leads to b 8 (0.46-0.75). D128 MHA / group 2
and d64 stay near parity and keep the backend.
:func:`place` reads a square causal mask as bottom-right (the same tiles), so
GQA 4 / 8 squares also take the packed full-prefill lead (#1809) from S = 512 and on cc 10.3 / page 64: 80 top-left
squares (S 512-8192, page 16 / 64, b 1 / 3, cuDNN 9.29.0.18) ran FROST at 0.45-0.98 of the backend on a B100 and
0.49-0.99 on a B300 (2026-10-31).

SM100 paged MHA prefixes (2026-11-27, ``_sm100_paged_mha_prefill``): on cc 10.0 / 10.3 a paged THD MHA prefix (S_q < S_kv) leads
at d256 up to S_q 2048 and at d64 within one 128-row Q tile, with any total-Q declaration. Study paged_thd_mha_placement_20261127
(inference harness paged context graph, cuDNN 9.24.0.43): a train sweep of 138 cells per part found FROST's first plan at
0.15-0.68 of the backend on every d256 cell and 0.18-0.54 on every one-tile d64 cell, none of which led before. Multi-tile
d64 ran 0.91-1.09 and unsplit d128 0.67-1.89; both keep their rules. A pre-registered holdout scored once (102 cells: heads
4-64, b 1-64, S_kv 2048-131072, pages 16 / 64 / 128, bf16 and f16, exact, ragged and undeclared total-Q) came to 0.365
(B200) / 0.344 (B300) of the measured default over its 90 changed cells, worst 0.656 / 0.665. The Rubin counterpart keys
apart in ``placement_table`` (``_sm107_paged_mha_split``).

SM120 per-tensor FP8 row (``sdpa_fwd_prefill_sm120_fp8``, offered by default): on cc 12.0 the
backend plans per-tensor FP8 SDPA only for d <= 128 with s_q > 1; it declines s_q == 1, d192x128, d256 and the
(256, 512] band, and every FP8 graph on cc 12.1 (DGX Spark), where the row is the only provider. Measured
2026-10-23 on an RTX PRO 6000 Server Edition (SM / memory clocks locked at 2100 / 12481 MHz) and an RTX 5090
(2400 / 14001 MHz), cuDNN 9.27.0.42, benchmark/attention_training/benchmark_single_sdpa.py (``cudnn`` against
``cudnn_oss``, torch-profiler kernel time), three alternating process pairs per case: 75 dense BSHD E4M3 graphs
(d64 / d128, 16/16 and 32/8 heads, b x s from 1 x 512 to 1 x 16k, causal and mask-free, chunks q512-4096 over
kv 4k-16k, decode-shaped q 2-16 over kv 8k, a 1k left window); FROST time over backend time, PRO 6000 / 5090:
  d64: 0.47-0.84 / 0.47-0.79
  decode-shaped (s_q 2-16): 0.32-0.34 / 0.28-0.29
  d128 prefill, led: 0.72-1.03 / 0.67-0.91 (the 1.03 is b4 32/8 q512 over kv 4096)
  d128 prefill, S_kv <= 512, or <= 1024 mask-free: 0.94-1.16 / 0.81-1.19 on 13-60 us launches -> TRAIL
Mean regret against the faster provider: 45 / 55 % with the backend first -> 0.2 / 0.9 %, no lead slower than
1.03x. Graph features the harness does not build (THD, padding mask, right band, block-scaled O, fused gate,
E5M2) TRAIL until measured.

SM120 per-tensor FP8 row, paged decode / MTP (``_fp8_paged_decode``: E4M3 page pools with a dense Q and E4M3 O, one row or
s_q 2-16 under the bottom-right diagonal, a left window allowed, no sink): LEAD at d64 / d128 and every group (study
f5h_paged_fp8kv_place_20261130, numbers in the PR). The backend plans no s_q == 1 or d > 128 graph here.

SM120 per-tensor FP8 row, d64 paged decode / MTP with a sink, window or not (``SM120_FP8_PAGED_SINK_HEADS``; study
sm120_fp8_paged_sink_d64_20261225, RTX PRO 6000 Server, h 8-64 / 1-8, b 1-128, s_q 1-8, KV 4k-131k, windows none / 127, eng11
leading): all 384 train cells ran 0.30 of the backend's time (worst 0.86). A 96-cell seeded holdout (windows none to 255) changed
96 / 65 cells at 0.30 / 0.29 of the default's time (worst 0.87 / 0.84; cuDNN 9.30.0.32 / 9.24.0.43).

SM120 per-tensor FP8 row, THD queries over E4M3 pages (``_sm120_fp8_paged_thd``: E4M3 Q/K/V/O, longest query >= 16 rows,
longest cache >= 1024 keys, pages of 16 / 32 / 64 tokens,
bottom-right causal, equal head dims 64 / 128 / 256, no window, sink, right band or gate): LEAD. Measured 2026-12-12 on an RTX PRO 6000 Server Edition,
cuDNN 9.24.0.43 and 9.30.0.22, benchmark/attention_inference/benchmark_single_attention.py (``--kv_cache_dtype fp8_e4m3
--cudnn_total_q exact``, ``cudnn`` against ``cudnn_oss``, graph replay x10). A 72-case grid (d64 / d128 / d256, pages 16 /
64, s_q 16-1024, kv 2048 / 16384, b 1 / 8, 32/8 heads) and a seeded 40-case holdout (d64 / d128, pages 16-64, s_q 16-4096,
kv 1024-32768, b 1-16, MHA to GQA8, half-filled Q or KV); FROST time over backend time, geomean (range; the grid's
geomean spans its s_q groups), 9.24 / 9.30:
  d64: grid 0.53-0.54 (0.48-0.58) / 0.61-0.63 (0.58-0.65), holdout 0.51 (0.31-0.67) / 0.56 (0.34-0.72)
  d128: grid 0.79-0.82 (0.74-0.86) / 0.90-0.92 (0.87-0.95), holdout 0.79 (0.54-0.98) / 0.88 (0.59-1.02)
  d256: the backend declines (9.24) or fails (9.30); FROST is the only provider.

SM120 per-tensor FP8 row with a sink (``_sm120_fp8_sink_leads``): measured 2026-11-07 on an RTX PRO 6000 and an
RTX 5090, cuDNN 9.27.0.42, dense BSHD E4M3 Q/K/V/O with unit descales, Amax_O and a per-head sink, bottom-right causal
(no mask at s_q == 1 without a window), d64 / d128, decode-shaped s_q 1-16 and prefill s_q 32-4096 over KV 512-128k,
with and without a 128-2000 left window, b 1-128, 7 + 6 head geometries (MHA to GQA64). Each case built once (heur A +
FALLBACK) and timed the first FROST plan against the first backend plan, interleaved over four rounds, best kept;
a seeded 192-case grid and a 64-case off-lattice holdout (other heads, batches, windows, unaligned KV) frozen before
timing. FROST time over backend time (geomean, range; train + holdout), PRO 6000 / 5090:
  d64, any s_q, window or not: 0.48 (0.09-1.33) / 0.45 (0.08-1.24) over 126 / 119 cases; the seven slower than the
    backend (1.06-1.33x) are all 11-13 us launches under a 96-128 key left window at s_q 16-595. That band (s_q > 4,
    window of 96-128 keys) mixes wins and losses, 0.26-1.33 with 5 / 2 of 10 slower, so it TRAILs up to the first
    measured winning window (384 keys at s_q 6-514: 0.70-0.99 / 0.69-0.77; ``SM120_FP8_SINK_SHORT_WINDOW``, no window in
    between was measured); s_q <= 4 under 96-128 windows ran 0.29-0.92 and keeps the lead. The cut was set after the
    PRO 6000 holdout showed its 1.33x, so the holdout is post-selection for it.
  d128 decode-shaped, no window: 0.52 (0.14-0.99) / 0.53 (0.14-1.04) over 32 / 29 cases
  d128 decode-shaped, windowed: 0.52-0.63 by split but up to 1.34 -> TRAIL
  d128 prefill: 0.83 / 0.88-0.90 mask-free, 0.98-1.10 windowed, up to 1.55 -> TRAIL
The default ran the backend on every case; with these leads no case runs slower than the default by more than 1.04x
(a 43 us d128 decode on the 5090), and mean regret against the faster plan goes 111 / 122 % (holdout 137 / 143 %) ->
22 / 24 % (20 / 19 %), the remainder in the classes left trailing.

SM120 MXFP8 row (``sdpa_fwd_prefill_sm120_mxfp8``, offered by default): the backend declines MXFP8
SDPA on cc 12.x ("MXFP8 SDPA is only supported on Blackwell Data Center architectures"), so the row is the only
provider there and leads every graph it admits.

Rows with no measurement rank after the backend (``TRAIL_ONLY_ROWS``): SM80, the SM100 MXFP8 explicit owners
(offered by default since 2026-11-16) together with the opt-in MXFP8 row they split, outside the windowed squares above,
and the SM107 D64 / D128 swap-AB decode row until a placement fit says where it leads.
On cc 8.x the K-prefetch body's bounded dense plan leads half-precision dense graphs with shape overrides
(``_sm80_dense_override_leads``). From cuDNN 9.30.0.38 the backend's engine 8 serves them when the override strides equal
the declared ones; below that build ``backend_guard`` leaves no backend plan. Study PREREG_SM80OVR_20261227 (A100, L40S;
cuDNN 9.30.0.38, declared-stride buffers): BF16 train 144 cells geomean 0.861 of eng8, 5 slower, worst 1.074; FP16 holdout
96 cells geomean 0.799, 3 slower, worst 1.044. cc 8.6 / 8.7 were not timed.
On cc 12.0 the SM80 later-parts body leads causal bf16 D512 GQA THD prefill of at least 128 query rows over paged K/V without a window or sink
(``_sm120_later_parts_d512_thd_lead``; study sm120_later_parts_d512_thd_20261225, RTX PRO 6000 Server, b 1 / 4, groups 8, s_q
128-32k, KV up to 131k, eng8 leading): all 172 train cells ran 0.63 of the backend's time (worst 0.89). A 64-cell seeded holdout
(groups 1-8, pages 16-64) ran 0.70 / 0.70 of the default's time (worst 1.01 / 1.02; cuDNN 9.30.0.32 / 9.24.0.43).

Rubin bf16 dense d256 GQA causal chunks past the 128-tile cap lead from a 32k cache (``SM107_D256_LONG_CHUNK_*``; study
sm107_dense_d256_longkv_20261117, cuDNN 9.30.0.4: FROST 0.49-0.60 of the backend from 32k, 0.68-0.72 below with worst cells up to
1.11; holdout scored once 0.488 / 0.543 on / off the tile, worst 1.055). qwen3.5 32/2 chunks at b 1 over 128k ran the backend at
2.3-2.95x. The class has no table entry (three single-feature studies failed); the hand rule already leads its short-cache cells.
Rubin bf16 dense causal chunks at any launch size (2026-11-27, ``_sm107_dense_chunk``): d64, d128 GQA within one Q tile, and d256
over a cache of at least 8 x S_q lead past the tile caps above (b 1-64, h_q <= 64, S_q 17-2048, S_kv 2k-128k). Study
rubin_dense_thd_prefill_20261127 (208 SMs, a development cuDNN build, the inference harness's dense context legs): a 150-cell train
sweep found FROST at 0.03-0.89 of the backend on every d64 cell, 0.23-0.84 on every d128 GQA chunk of at most 128 queries and at
most 0.71 on every d256 chunk over 8 x S_q; longer d128 chunks ran 0.66-1.73 and d256 nearer the square 0.98-1.20, so they keep
the caps. A pre-registered 84-cell holdout, scored once, came to 0.443 of the measured default over its 62 changed cells (worst
1.012); its 22 controls kept their plans.
Rubin bf16 dense d192 x 128 causal chunks (MHA and GQA) from S_q 512 over a 32k cache lead the same way (``SM107_D192_LONG_CHUNK_*``;
study sm107_dense_d192x128_long_cache_20261118, cuDNN 9.30.0.8: changed train cells 0.57-0.60, worst 0.785; holdout scored once
0.647-0.783, worst 1.030); 256-query chunks lost up to 1.49. kimi_k2 / deepseek_v3 MHA and mimo GQA chunks over 64k-128k ran the
backend at 2.0-2.4x. A table entry would drop the hand rule's other leads (S_q 16 MHA, 8k caches), so this extends the rule.
Rubin bf16 dense d128 GQA causal chunks whose group the row packs whole lead up to 512 launch tiles from an 8k cache
(``SM107_D128_WHOLE_PACK_*``; study sm107_dense_d128_longkv_v2_20261118, cuDNN 9.30.0.8: changed train cells 0.822, worst 1.027;
holdout scored once 0.930 / 0.918, worst 0.993). Groups the row runs unpacked (3, 5, 6, 7) lost up to 2.0x past the 256-tile cap
(sm107_dense_d128_longkv_20261117) and keep it.
Rubin bf16 dense d256 GQA single-row decode on the decode tile leads when its planned launch has at least
``SM107_D256_DECODE_MIN_CTAS`` CTAs: b x h_q / pack x the planned split (study sm107_dense_d256_q1_cta_v2_20261118, cuDNN 9.30.0.8).
FROST lost (1.04-1.66) only on unsplit launches of fewer than 32 CTAs (8-16 KV tiles, b x h_kv < 32); split launches over long
caches ran 0.35-0.85 of the backend and unsplit launches of 32 CTAs or more 0.51-0.93; holdout scored once 0.795 / 0.926 on / off
the tile (worst 1.092). It replaces sm107_decode_q1_20261112's d256 entries, whose cost threshold ran the backend on qwen3.5 b 1
decode over 8k-32k keys at 1.5-2.1x FROST's time. f16 follows the same rule (study f16_transfer_rubin_gen2_20261129: 6 changed f16
cells at 0.550, worst 0.711).
SM100 / SM103 nonpaged BF16 d128 MHA causal THD (2026-10-25, ``NONPAGED_D128_MHA_THD_*``): one Q head per KV head cannot
pack, so the lead is the unpacked FROST plan; it leads the backend when the declaration admits no chunk over a longer
cache (equal Q and KV extents and, with packed totals declared, equal totals), the declared cache holds at least 4096
tokens and each sequence carries at least 512 declared Q tokens (the extent, or the declared total spread over the batch),
on cc 10.0 and cc 10.3; it trails below that. A declared Q extent below the KV extent, or a Q total declared alone or
below the KV total, keeps the backend. FlashInfer's ragged declaration without totals is one graph per shape class at its
cache shape for both Q and KV, so the rule decides once per class; its bounded Q total under CUDA graphs keeps the
backend.
SM100 / SM103 nonpaged BF16 d64 causal THD (2026-10-26, ``NONPAGED_D64_THD_*``): d64 THD cannot pack, so the lead is the
unpacked FROST plan for any whole-number head ratio; it leads the backend when the declaration admits no chunk over a
longer cache (equal Q and KV extents and, with packed totals declared, equal totals) and each sequence carries at least
512 declared tokens, on cc 10.0 and cc 10.3, and trails below that.

"""

from __future__ import annotations

import copy
from contextlib import nullcontext
from dataclasses import replace
from typing import Optional

import cudnn

from .config_common import pack_gqa_supported
from .engines import (
    Capabilities,
    _selected_d_shape,
    _synth_kv_padding,
    d256_decode_tile_selected,
    rubin_dense_d128_shared_leg,
    sm100_legacy_policy_spec,
    sm90_wide_head_mismatch,
    thd_stats_ragged,
)

LEAD = "lead"  # FROST's proposals ahead of the backend block
TRAIL = "trail"  # the backend block ahead of FROST's proposals

# SM100 f16/bf16 thresholds (provenance in the module docstring).
DECODE_SHAPED_MAX_S_Q = 16  # spec-decode verify depth; the backend has no decode-class engine above s_q == 1
SHORT_QUERY_MIN_KV_TOKENS = 2048  # lower measured KV bound for d512 prefill placement
SQ1_MIN_KV_UNITS = 32  # s_q == 1, d256 / d512: b * h_kv from which FROST wins at every kv (0.54-0.75)
SQ1_SMALL_BATCH_MIN_UNITS = 4  # s_q == 1, d256: below 4 units FROST loses up to 128k KV (1.07-2.9)
SQ1_SMALL_BATCH_MIN_KV_TOKENS = 2**16  # s_q == 1, d256, 4 <= units < 32: KV tokens in flight (units * s_kv) from which FROST wins (0.74-0.97)
SQ1_MQA_MIN_Q_HEADS = 32  # s_q == 1, d512 (one KV head): FROST packs the query group
SQ1_MQA_MIN_KV_TOKENS = 131072  # small-batch shortcut: shortest verified winning KV length; keep shorter caches on backend
# s_q == 1, d512 (SM100): KV tokens in flight (b * h_kv * s_kv) from which FROST wins, by query-head count; one KV unit needs twice that.
SQ1_D512_MIN_KV_TOKENS_WIDE = 2**14  # h_q >= 32: 0.57-0.94 at the bound, 1.02-1.04 below
SQ1_D512_MIN_KV_TOKENS_NARROW = 2**15  # h_q < 32: 0.56-0.92 at the bound, 1.09-1.13 below
SQ1_D512_WIDE_Q_HEADS = 32
SQ1_D512_UNSPLIT_MIN_UNITS = 16  # s_q == 1, d512, S_kv off the KV tile (no split): 24 units 0.10-0.66, 12 units 0.96, 2-3 units 1.01-2.17
SQ1_D576_MIN_WORK = 2**20  # the #1933 hand floor; see the D576 arm in _place_sm100_f16
D512_PREFILL_MIN_Q_ROWS = 4096  # d512 prefill below a 2k cache: b * h_q * s_q from which FROST wins (0.39-0.88); 2048 rows lose 1.14-1.24
# nonpaged d512 THD prefill (module docstring): the measured box
D512_THD_PREFILL_MAX_BATCH = {(10, 0): 2, (10, 3): 2, (10, 7): 16}  # by device cc; the declared b bounds the padded envelope
D512_THD_PREFILL_MIN_S_Q = 256
D512_THD_PREFILL_MAX_GROUP = 8
# chunked prefill (a chunk attending to a longer cache), by launch size in 128-row Q tiles (b * h_q * ceil(s_q / 128)):
CHUNKED_MAX_Q_TILES = 128  # <= 128 tiles wins from a 4k cache (0.30-0.89, d64-d256); 256 tiles loses 1.02-1.07 for d64/d128
SM107_D128_CHUNKED_MAX_Q_TILES = 256  # Rubin bf16 d128 chunks: study sm107_dense_d128_chunk_tiles_20261117 (module docstring)
SM107_D128_CHUNKED_MIN_S_Q = 256  # ... from the study's smallest S_q; below it the edge supplement lost 1.37x (module docstring)
# Rubin dense bf16 causal chunks at any launch size (study rubin_dense_thd_prefill_20261127, module docstring): d64, d128 GQA within
# one Q tile, d256 over a cache of at least SM107_DENSE_D256_CHUNK_MIN_KV_PER_Q x S_q.
SM107_DENSE_CHUNK_KV = (2048, 131072)
SM107_DENSE_CHUNK_MAX_B = 64
SM107_DENSE_CHUNK_MAX_HEADS = 64
SM107_DENSE_CHUNK_MAX_S_Q = 2048
SM107_DENSE_D128_CHUNK_MAX_S_Q = 128
SM107_DENSE_D256_CHUNK_MIN_KV_PER_Q = 8
SM107_D256_LONG_CHUNK_MIN_KV = 32768  # Rubin bf16 d256 GQA causal chunks lead past the tile cap from this cache (module docstring)
SM107_D256_LONG_CHUNK_MIN_S_Q = 256  # ... from the study's smallest S_q
SM107_D192_LONG_CHUNK_MIN_KV = 32768  # Rubin bf16 d192 x 128 causal chunks lead past the tile cap from this cache (module docstring)
SM107_D192_LONG_CHUNK_MIN_S_Q = 512  # ... from the study's smallest winning S_q (256 lost up to 1.49x)
SM107_D128_WHOLE_PACK_MAX_Q_TILES = 512  # Rubin bf16 d128 GQA chunks the row packs whole lead up to this many tiles (module docstring)
SM107_D128_WHOLE_PACK_MIN_KV = 8192  # ... from this cache
SM107_D128_WINDOW_MTP_MIN_KV = 65536  # Rubin d128 windowed MTP over a cache this long keeps the backend in two bands (module docstring):
SM107_D128_WINDOW_MTP_UNITS_BAND = (32, 95)  # ... b x h_kv in this band with a window of at most 8 KV tiles,
SM107_D128_WINDOW_MTP_NEAR_PARITY_TILES = 4  # ... or a window of at most this many tiles at S_q >= 4 below 96 units
SM107_D128_WINDOW_UNPACKED_MAX_UNITS = 4  # Rubin d128 windowed MTP / verify the row does not pack whole leads at b x h_kv <= this ...
SM107_D128_WINDOW_UNPACKED_MIN_TILES = 8  # ... with a window of at least this many KV tiles (module docstring)
SM107_D256_DECODE_MIN_CTAS = 32  # Rubin bf16 dense d256 GQA single-row decode leads from this many planned CTAs (module docstring)
CHUNKED_MIN_KV_TOKENS = 4096
THD_PACKED_MIN_KV_TOKENS = 512  # exclusive: unsplit packed THD at KV 512 measured 1.0-1.54x the backend
NONPAGED_D256_THD_MIN_Q = 256  # nonpaged d256 THD lead: query tokens per request
THD_PACKED_GQA2_MIN_KV_TOKENS = 4096  # GQA2 packs two heads a tile: large batches on a 1-2k cache lost up to 1.26x
# Small unsplit packed launches lose to the backend (KV 576-1024 below ~110 query rows per SM: up to
# 1.43x on B200 and a 68-SM SM100); 8192 rows lost on B200 (148 SMs) and won 0.71-0.89 on 68 SMs.
THD_PACKED_MIN_Q_ROWS_PER_SM = 110  # h_q * (b * s_q, or a smaller declared token total) per SM
THD_PACKED_LONG_Q = 256  # ... except long sequences (by declared total / b): Q256 KV1024 at 4096-8192 rows ran 0.79-0.81
THD_PACKED_LONG_Q_MIN_KV = 1024
NONPAGED_D128_MHA_THD_MIN_TOKENS = 512  # unpacked MHA d128 THD: declared per-sequence Q extent from which FROST leads
NONPAGED_D128_MHA_THD_MIN_KV_TOKENS = 4096  # ... over a declared cache of at least this many tokens
NONPAGED_D128_MHA_THD_CCS = ((10, 0), (10, 3))
NONPAGED_D64_THD_MIN_TOKENS = 512  # unpacked d64 THD: declared per-sequence Q and KV extent from which FROST leads
NONPAGED_D64_THD_CCS = ((10, 0), (10, 3))


def _declared_q_total(facts) -> int:
    """The declared Q token total of a THD graph: ``max_total_seq_len_q`` when the graph declares one (an explicit
    zero included), else the dense envelope ``b * s_q``."""
    return facts.b * facts.s_q if facts.max_total_seq_len_q is None else facts.max_total_seq_len_q


def _thd_declared_without_prefix(facts) -> bool:
    """Whether the declaration admits no chunk over a longer cache: equal Q and KV extents and, when the graph declares
    packed token totals, equal totals (a Q total alone, or unequal totals, leave room for sequences whose cache is longer
    than their query)."""
    return facts.s_q == facts.s_kv and facts.max_total_seq_len_q == facts.max_total_seq_len_kv


def _thd_declared_tokens_per_sequence(facts) -> int:
    """The declared Q tokens one sequence can carry: the extent, or the declared total spread over the batch."""
    return min(facts.s_q, -(-_declared_q_total(facts) // max(facts.b, 1)))


CHUNKED_SQUARE_MIN_KV_TOKENS = 32768  # s_q == s_kv at <= 128 tiles: kept from the 2026-09-18 bound, not re-measured

# B200 paged THD prefill shard; conservative bounds on graph declarations.
PAGED_D256_PREFILL_HEADS = frozenset({(16, 2), (8, 1), (4, 1), (2, 1)})
PAGED_D256_PREFILL_PAGE_SIZES = frozenset({16, 128})
PAGED_D256_PREFILL_MIN_Q = 2048
PAGED_D256_PREFILL_MAX_KV = 32768
PAGED_D256_PREFILL_MAX_BATCH = 4


# SM120 f16/bf16 thresholds.
SM120_SQ1_MIN_KV_UNITS = 8  # s_q == 1: b * h_kv below this (b = 1) loses 1.13-1.85 on every head dim
SM120_SQ1_D256_MIN_KV_UNITS = 12  # s_q == 1, d256: 8 units at 2k KV lost 1.55x; 12+ ran 0.74-1.04 (cuDNN 9.27)
SM120_SQ1_MAX_GQA_GROUP = 64  # s_q == 1, d512: a wider group leads when it is a power of two (fills the packed tile), else trails
SM120_PAGED_SQ1_D512_MIN_GROUP = 40  # s_q == 1, paged d512: <= 32 heads lose 1.06-1.75 at any batch (sm120_paged_d512_q1_v2_20261117)
SM120_PAGED_SQ1_MLA_MIN_GROUP = 32  # ... paged D576/V512 over K/V of Q's dtype: both the shared and the separate-V tile lead (sm120_mla_split_20261224)
SM120_PAGED_MTP_D128_MIN_GROUP = 4  # bf16 paged d128 MTP: from this group FROST leads at any size (sm120_paged_d128_mtp_v7_20261117) ...
SM120_PAGED_MTP_D128_MAX_LOG2_TILES = 5.5  # ... and a smaller group up to 2^5.5 tiles (b * h_kv), as the retired table entries did
_SM120_PAGED_MTP_D128_CLASS = ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "gqa")
SM120_PAGED_WINDOW_SQ1_D192_MAX_LOG2_TILES = 6.5  # bf16 paged d192 x 192 windowed decode leads up to 2^6.5 KV-head tiles ...
_SM120_PAGED_WINDOW_SQ1_D192_CLASS = ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (192, 192), "q1", "paged", "window", False, "gqa")
SM120_PAGED_THD_NARROW_HEAD = 64  # THD over paged KV: only heads up to this width lead short queries (module docstring)
SM120_PAGED_THD_SHORT_Q = 256  # ... and only while one wave holds the units: the unpacked tile reads the cache once per query head
SM120_PAGED_THD_Q_TILE = 128  # query rows per unit (the tile heuristics pick for THD over paged KV)
SM120_PAGED_THD_SINGLE_MAX_WAVES = 3  # a single longer D64 sequence leads up to this many waves of units
SM120_PAGED_THD_SINGLE_D128 = (128, 128)  # a single longer D128 sequence leads ...
SM120_PAGED_THD_SINGLE_D128_MIN_KV = 4096  # ... over at least this many keys ...
SM120_PAGED_THD_SINGLE_D128_WAVE_DIV = 2  # ... while its units fill at most 1 / this of a wave (wider launches ran up to 1.12x)
# Backend engines that run single-sequence SM120 paged THD prefill at least as fast as the half general tile (eng11, which cuDNN
# 9.30 leads with; 9.24 leads eng8).
SM120_PAGED_THD_FAST_BACKEND_ENGINES = frozenset({11})
SM120_PAGED_THD_WIDE_HEAD = 128  # wider heads (D192 / D256 tiles) follow _sm120_paged_thd_wide_lead
SM120_PAGED_THD_WIDE_MIN_SQ = 64  # wide heads: 16 query rows lost at every size
SM120_PAGED_THD_WIDE_MIN_WINDOW = 512  # wide heads with d_v < d_qk: a shorter band (cuDNN length) trails
SM120_PAGED_THD_WIDE_SHORT_MIN_KV = 512  # wide heads, s_q <= SM120_PAGED_THD_SHORT_Q: fewer keys trail, as do a band and a sink
SM120_PAGED_THD_WIDE_V_MIN_SQ = 2048  # D_v > D_qk > SM120_PAGED_THD_NARROW_HEAD: shorter queries trail ...
SM120_PAGED_THD_WIDE_V_MIN_WAVES = 2  # ... as do fewer than this many waves of units
SM120_PAGED_THD_WIDE_PARTIAL_MAX_TILES = 8  # D_v < D_qk: up to this many query tiles with the last at most half full trail
SM120_PAGED_THD_PACKED_D256 = (256, 256)  # the D256 tile leads wherever its first THD plan packs the GQA group or splits KV (module docstring)
SM120_PAGED_THD_D256_SQ1_PACK_MIN_KV = 8192  # ... one-row queries on a packed, unsplit plan: from this many keys, within one wave
SM120_PAGED_THD_WIDE_M64_SQ = 64  # D_v < D_qk: up to this many query rows run on one 64-row tile (heuristics._SM120_THD_WIDE_SHORT_TILE_M)
SM120_PAGED_THD_WIDE_M64_WIDTHS = ((192, 128), (256, 128))  # (D_qk, D_v) the study timed (heuristics._SM120_THD_WIDE_SHORT_WIDTHS)
SM120_PAGED_THD_WIDE_M64_MASKED_MIN_KV = 8192  # ... a sink or a band of SM120_PAGED_THD_WIDE_MIN_WINDOW keys leads over this many keys
SM120_PAGED_THD_WIDE_M64_MASKED_MAX_KV = 65536  # ... up to this many (the longest cache timed)
SM120_PAGED_THD_WIDE_M64_MASKED_PAGES = (16, 32, 64)  # ... on these page sizes
SM120_PAGED_THD_WIDE_M64_MASKED_MIN_UNITS = 16  # ... with at least this many 64-row tiles (fewer, down to one unsplit CTA, were not timed)
SM120_PAGED_THD_SHORT_MIN_KV = 512  # narrow unpacked short queries: shorter caches trail (1.04-1.13 at 256 keys)
SM120_PAGED_THD_PACK_MAX_SQ = 64  # GQA D64: up to this many query tokens lead packed (heuristics._SM120_THD_PACK_MAX_SQ) ...
SM120_PAGED_THD_PACK_MIN_UNITS = 64  # ... once b * h_kv * ceil(s_q * G / 128) packed units fill this many (heuristics._SM120_THD_PACK_MIN_UNITS)
SM120_PAGED_THD_PACK_WIDE_MAX_SQ = 32  # GQA D128 leads a filled packed launch only up to this many query tokens ...
SM120_PAGED_THD_PACK_WIDE_MIN_GROUP = 4  # ... with at least this many query heads sharing each KV head
SM120_PAGED_THD_SPLIT_MAX_UNITS = 64  # fewer 128-row units than this (packed or not) split KV on the general tile and lead ...
SM120_PAGED_THD_SPLIT_WIDE_MIN_KV = 2048  # ... over SM120_PAGED_THD_SHORT_MIN_KV keys at D64 and this many at D128
# One-row THD queries lead on the packed KV split up to this many b * h_kv units, by head dim (module docstring).
SM120_PAGED_THD_SQ1_MAX_UNITS = {64: 64, 128: 32}


def _sm120_paged_thd_split_lead(facts, units: int) -> bool:
    """Whether a plain short THD launch of ``units`` 128-row units leads on the general tile's KV split (module docstring). Padded
    Stats have no split, and the unsplit launch trails."""
    if units >= SM120_PAGED_THD_SPLIT_MAX_UNITS or facts.d_qk != facts.d_v or facts.window_left is not None or facts.has_sink:
        return False
    if not thd_stats_ragged(facts):
        return False
    if facts.d_qk == SM120_PAGED_THD_NARROW_HEAD:
        return facts.s_kv >= SM120_PAGED_THD_SHORT_MIN_KV
    return facts.d_qk == SM120_PAGED_THD_WIDE_HEAD and facts.s_kv >= SM120_PAGED_THD_SPLIT_WIDE_MIN_KV


def _sm120_paged_thd_packed_lead(facts) -> bool:
    """Whether a plain short GQA THD graph leads on the packed general tile (module docstring)."""
    if facts.window_left is not None or facts.has_sink or facts.h_q == facts.h_kv:
        return False
    # The lead is the packed plan's: a group the tile cannot hold has none.
    if not pack_gqa_supported(facts.h_q, facts.h_kv, SM120_PAGED_THD_Q_TILE, requires_divisible=False):
        return False
    group = facts.h_q // facts.h_kv
    units = facts.b * facts.h_kv * -(-facts.s_q * group // SM120_PAGED_THD_Q_TILE)
    if facts.s_q > SM120_PAGED_THD_PACK_MAX_SQ:
        return False
    if units < SM120_PAGED_THD_SPLIT_MAX_UNITS:
        return _sm120_paged_thd_split_lead(facts, units)
    if (facts.d_qk, facts.d_v) == (SM120_PAGED_THD_NARROW_HEAD, SM120_PAGED_THD_NARROW_HEAD):
        return units >= SM120_PAGED_THD_PACK_MIN_UNITS
    if (facts.d_qk, facts.d_v) == (SM120_PAGED_THD_WIDE_HEAD, SM120_PAGED_THD_WIDE_HEAD):
        return facts.s_q <= SM120_PAGED_THD_PACK_WIDE_MAX_SQ and group >= SM120_PAGED_THD_PACK_WIDE_MIN_GROUP
    return False


def _sm120_paged_thd_d256_lead(facts) -> bool:
    """Whether the D256 tile's first plan leads a bottom-right causal (or unmasked one-row) THD graph over paged K/V on SM120
    (module docstring)."""
    from .heuristics import planned_launch, sm120_d256_split_mask

    if (facts.d_qk, facts.d_v) != SM120_PAGED_THD_PACKED_D256 or not sm120_d256_split_mask(facts):
        return False

    launch = planned_launch(facts)
    if launch is None or (launch.pack_g == 1 and launch.split_kv == 1):
        return False
    return launch.split_kv > 1 or facts.s_q > 1 or (facts.s_kv >= SM120_PAGED_THD_D256_SQ1_PACK_MIN_KV and facts.b * facts.h_kv <= (facts.device_sm_count or 0))


def _sm120_paged_thd_wide_lead(facts) -> bool:
    """Whether FROST leads a THD-query, paged-KV half graph with max(D) > 128 on SM120 (module docstring)."""
    if _sm120_paged_thd_d256_lead(facts):
        return True
    tiles = -(-facts.s_q // SM120_PAGED_THD_Q_TILE)
    units = facts.b * facts.h_q * tiles
    short_plain = facts.window_left is None and not facts.has_sink and facts.s_kv >= SM120_PAGED_THD_WIDE_SHORT_MIN_KV
    if (facts.d_qk, facts.d_v) in SM120_PAGED_THD_WIDE_M64_WIDTHS and facts.s_q <= SM120_PAGED_THD_WIDE_M64_SQ:
        # One 64-row tile per sequence and head: plain launches lead within one wave of them on the KV split, which padded Stats lack.
        # A sink or a wide band runs unsplit (the THD split heuristic excludes them) and leads only on the measured caches, pages
        # and tile counts. Only bottom-right causal was measured.
        split = thd_stats_ragged(facts)
        masked = facts.window_left is not None or facts.has_sink
        wide_band = facts.window_left is None or facts.window_left + 1 >= SM120_PAGED_THD_WIDE_MIN_WINDOW
        if masked:
            cache = (
                SM120_PAGED_THD_WIDE_M64_MASKED_MIN_KV <= facts.s_kv <= SM120_PAGED_THD_WIDE_M64_MASKED_MAX_KV
                and facts.page_size in SM120_PAGED_THD_WIDE_M64_MASKED_PAGES
                and units >= SM120_PAGED_THD_WIDE_M64_MASKED_MIN_UNITS
            )
        else:
            cache = facts.s_kv >= SM120_PAGED_THD_WIDE_SHORT_MIN_KV
        return wide_band and cache and split and facts.causal and facts.bottom_right and 0 < units <= (facts.device_sm_count or 0)
    if not facts.device_sm_count or facts.s_q < SM120_PAGED_THD_WIDE_MIN_SQ or units < facts.device_sm_count // 2:
        return False
    if facts.d_v > facts.d_qk > SM120_PAGED_THD_NARROW_HEAD:
        return facts.s_q >= SM120_PAGED_THD_WIDE_V_MIN_SQ and units >= SM120_PAGED_THD_WIDE_V_MIN_WAVES * facts.device_sm_count
    half_tail = (facts.s_q - 1) % SM120_PAGED_THD_Q_TILE < SM120_PAGED_THD_Q_TILE // 2
    if facts.d_v < facts.d_qk and tiles <= SM120_PAGED_THD_WIDE_PARTIAL_MAX_TILES and half_tail:
        return False
    if facts.s_q <= SM120_PAGED_THD_SHORT_Q and not short_plain:
        return False
    narrow_band = facts.window_left is not None and facts.window_left + 1 < SM120_PAGED_THD_WIDE_MIN_WINDOW
    return not (facts.d_v < facts.d_qk and narrow_band)


def _sm120_paged_dense_q_lead(facts) -> bool:
    """Whether FROST leads a dense-query (padded, non-THD) paged-KV half graph on the SM120 prefill body (module docstring)."""
    if (facts.d_qk, facts.d_v) == SM120_PAGED_MTP_D192 and 1 < facts.s_q <= DECODE_SHAPED_MAX_S_Q:
        return _sm120_paged_mtp_d192_lead(facts)
    from .heuristics import _sm120_paged_mtp_d192x128, planned_plan

    if _sm120_paged_mtp_d192x128(facts):
        # An unpacked held plan re-reads K/V once per query head and trails the backend.
        plan = planned_plan(facts)
        return plan is not None and bool(plan[1].pack_gqa)
    if not (
        facts.kv_dtype == facts.dtype
        and facts.d_qk == facts.d_v
        and facts.d_qk in SM120_PAGED_DENSE_Q_HEAD_DIMS
        and facts.page_size in SM120_PAGED_DENSE_Q_PAGES
        and SM120_PAGED_DENSE_Q_MIN_KV <= facts.s_kv <= SM120_PAGED_DENSE_Q_MAX_KV
        and facts.causal
        and facts.bottom_right
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening)
    ):
        return False
    if facts.d_qk == 128 and facts.s_q < SM120_PAGED_DENSE_Q_D128_MIN_S_Q:
        return False
    # Counted on the 64-row tile whatever plan runs: the tile and packing the plan picks are not visible here.
    tiles = facts.b * facts.h_q * -(-facts.s_q // SM120_PAGED_DENSE_Q_TILE)
    return 0 < tiles <= (facts.device_sm_count or 0)


def _sm120_later_parts_d512_thd_lead(facts) -> bool:
    """Whether the SM80 later-parts body leads causal D512 GQA THD prefill over paged half K/V on cc 12.0 (module docstring).
    A hand rule because the class key does not tell THD from padded-Q paged graphs (Rule S12)."""
    return (
        facts.device_cc == SM120_LATER_PARTS_D512_CC
        and facts.thd
        and facts.has_paged_kv
        and (facts.d_qk, facts.d_v) == SM120_LATER_PARTS_D512
        and facts.dtype == cudnn.data_type.BFLOAT16
        and facts.kv_dtype == facts.dtype
        and facts.page_size in SM120_LATER_PARTS_D512_PAGES
        and facts.s_q >= SM120_LATER_PARTS_D512_MIN_S_Q
        and facts.causal
        and (facts.bottom_right or facts.s_q == facts.s_kv)
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening)
        and bool(facts.h_kv)
        and facts.h_q > facts.h_kv
        and facts.h_q % facts.h_kv == 0
    )


def _sm120_paged_mtp_d192_lead(facts) -> bool:
    """Whether FROST leads padded D192 MTP rows over paged half K/V past the decode tile (module docstring)."""
    return (
        facts.kv_dtype == facts.dtype
        and facts.page_size in SM120_PAGED_MTP_D192_PAGES
        and facts.s_kv >= SM120_PAGED_MTP_D192_MIN_KV
        and facts.causal
        and facts.bottom_right
        and not (facts.has_sink or facts.right_band_widening)
        and facts.b * facts.h_kv >= SM120_PAGED_MTP_D192_MIN_UNITS
    )


def _sm120_paged_body_split_lead(spec, facts) -> bool:
    """Whether SM120 paged D128 MTP off the decode tile, or D64 / D128 MTP the decode tile declines, runs a KV-split first plan,
    which leads ahead of the class's entries (module docstring)."""
    from cudnn.sdpa import placement_table
    from .heuristics import _sm120_paged_mtp_d192x128, _sm120_paged_mtp_off_decode, planned_launch

    in_domain = placement_table._sm120_paged_body(spec.name, facts) or _sm120_paged_mtp_off_decode(facts) or _sm120_paged_mtp_d192x128(facts)
    if spec.name != "sdpa_fwd_prefill_sm120" or not in_domain:
        return False
    launch = planned_launch(facts)
    return launch is not None and launch.split_kv > 1


def _sm120_paged_thd_lead(facts) -> bool:
    """Whether FROST leads a THD-query, paged-KV half graph on SM120 (module docstring)."""
    if facts.s_q < 2 and (facts.d_qk, facts.d_v) == SM120_PAGED_THD_PACKED_D256:
        return _sm120_paged_thd_d256_lead(facts)
    if facts.s_q < 2:
        # The unpacked tile trails one-row queries; the packed split leads only small launches.
        units = facts.b * facts.h_kv
        if facts.h_q == facts.h_kv or not pack_gqa_supported(facts.h_q, facts.h_kv, SM120_PAGED_THD_Q_TILE, requires_divisible=False):
            return False
        return units <= SM120_PAGED_THD_SQ1_MAX_UNITS.get(facts.d_qk, 0) and _sm120_paged_thd_split_lead(facts, 0)
    if max(facts.d_qk, facts.d_v) > SM120_PAGED_THD_WIDE_HEAD:
        return _sm120_paged_thd_wide_lead(facts)
    narrow = max(facts.d_qk, facts.d_v) <= SM120_PAGED_THD_NARROW_HEAD
    masked = facts.window_left is not None or facts.has_sink
    units = facts.b * facts.h_q * -(-facts.s_q // SM120_PAGED_THD_Q_TILE)
    sms = facts.device_sm_count or 0
    if facts.s_q <= SM120_PAGED_THD_SHORT_Q:
        plain_narrow = narrow and not masked and units <= sms and facts.s_kv >= SM120_PAGED_THD_SHORT_MIN_KV
        return _sm120_paged_thd_packed_lead(facts) or _sm120_paged_thd_split_lead(facts, units) or plain_narrow
    behind_fast = facts.backend_lead_engine in SM120_PAGED_THD_FAST_BACKEND_ENGINES
    if masked:
        return narrow and facts.b == 1 and not behind_fast  # windowed batches were not measured
    if facts.b > 1:
        return True
    if (facts.d_qk, facts.d_v) == SM120_PAGED_THD_SINGLE_D128 and facts.s_kv >= SM120_PAGED_THD_SINGLE_D128_MIN_KV and not facts.right_band_widening:
        # One D128 sequence over a long cache leads while its tiles fill at most half a wave, on the measured launch only: the
        # unpacked 128-row tile with a KV split (the backend splits nothing there).
        from .heuristics import planned_launch

        launch = planned_launch(facts)
        measured = launch is not None and launch.tile_m == SM120_PAGED_THD_Q_TILE and launch.pack_g == 1 and launch.split_kv > 1
        return measured and units * SM120_PAGED_THD_SINGLE_D128_WAVE_DIV <= sms
    return narrow and not behind_fast and units <= SM120_PAGED_THD_SINGLE_MAX_WAVES * sms


# SM90 f16/bf16 thresholds.
SM90_SQ1_MIN_Q_ROWS = 512  # s_q == 1 (no split-KV on SM90): b * h_q >= 512 wins 0.25-0.95; 256 is parity, below loses up to 33x
SM90_D128_MHA_TRAIL_MAX_SQ = 128  # exact dense d128, MHA with s_q <= 128 (memory-bound): 1.03 of the backend's time
SM90_D128_MHA_TRAIL_MAX_L = 3.5  # exact dense d128, causal MHA with at most 3.5 KV tiles per Q tile: 1.00-1.06
# Backend engines that lead SM90 paged THD D256 prefill past 64 query rows faster than the packed body (eng9 from cuDNN 9.25 on;
# 9.24 leads eng8, about 4x slower there).
SM90_PAGED_THD_D256_FAST_BACKEND_ENGINES = frozenset({9})
# ... and the share of that engine's launched tile capacity doing useful work (_sm90_backend_tile_use) from which it leads them.
SM90_PAGED_THD_D256_MAX_BACKEND_TILE_USE = 0.9
# Backend engines that run B200 paged d192 x 128 GQA context faster than FROST once FROST's 128-row query tiles overflow one wave
# at the shortest query length the class leads from, and the first backend that runs them on it. Older backends rank eng10
# first too but run eng8, about 4x slower than FROST, so the lead engine alone does not say which one runs.
SM100_PAGED_D192X128_FAST_BACKEND_ENGINES = frozenset({10})
SM100_PAGED_D192X128_FAST_BACKEND_SINCE = 92900
SM100_PAGED_D192X128_FAST_BACKEND_MAX_S_Q = 256
# Backend engines that run B200 paged THD d128 prefill in the `prefill_short_q` class (unpacked, unsplit) faster than FROST's unpacked
# multi-Q plan once its 2-CTA clusters overflow one wave, for MHA and groups up to SM100_PAGED_UNPACKED_FAST_BACKEND_MAX_GROUP, and the
# first backend that runs one there. The class's entries were priced against the eng8 cuDNN 9.24 runs, which FROST beats.
SM100_PAGED_UNPACKED_FAST_BACKEND_ENGINES = frozenset({10})
SM100_PAGED_UNPACKED_FAST_BACKEND_SINCE = 92900
SM100_PAGED_UNPACKED_FAST_BACKEND_MAX_GROUP = 2
# cc 10.0 windowed paged single-row D128 decode on the single-Q tile (`_sm100_window_decode_single_q_trails`): an in-launch KV fold
# costs about SM100_WINDOW_DECODE_FOLD_STEPS KV tile steps per CTA. From SM100_WINDOW_DECODE_FAST_BACKEND_SINCE the backend's
# SM100_WINDOW_DECODE_FAST_BACKEND_ENGINES run launches of SM100_WINDOW_DECODE_FAST_BACKEND_WAVES or more waves faster than FROST;
# earlier backends run the same engine and knobs slower there, so the lead engine alone does not say which one runs.
SM100_WINDOW_DECODE_FOLD_STEPS = 2
SM100_WINDOW_DECODE_FAST_BACKEND_ENGINES = frozenset({10})
SM100_WINDOW_DECODE_FAST_BACKEND_SINCE = 93000
SM100_WINDOW_DECODE_FAST_BACKEND_WAVES = 4
# Backend engines that run native nonpaged THD one-row graphs on the SM100 family faster than FROST's unsplit plans. Backends before
# cuDNN 9.30.0.39 rank eng10 (eng18 on cc 10.7) first there, which FROST beats at every length.
THD_Q1_FAST_BACKEND_ENGINES = frozenset({8})
THD_Q1_FAST_BACKEND_ROWS = {(10, 0): "sdpa_fwd_prefill_sm100", (10, 3): "sdpa_fwd_prefill_sm100", (10, 7): "sdpa_fwd_prefill_sm107"}
# (cc, D, group) of the one-row THD classes whose unsplit FROST launch trails such an engine, both dtypes and both KV-tile sides. The
# other classes keep their lead: FROST's unsplit multi-Q still beats eng8 there.
THD_Q1_BEHIND_FAST_BACKEND = (
    ((10, 0), 64, "gqa"),
    ((10, 0), 64, "gqa_unpacked"),
    ((10, 0), 64, "mha"),
    ((10, 0), 128, "gqa"),
    ((10, 0), 128, "mha"),
    ((10, 3), 64, "gqa"),
    ((10, 3), 64, "gqa_unpacked"),
    ((10, 3), 64, "mha"),
    ((10, 3), 128, "gqa"),
    ((10, 7), 128, "mha"),
)
# Per device, the shortest cache from which a split one-row D64 / D128 launch still leads such an engine: a two-way split of an 8-tile
# cache runs about twice eng8's time.
THD_Q1_FAST_BACKEND_SPLIT_MIN_KV = {(10, 0): 1753}
# The first backend whose eng10 finalizes these graphs on cc 10.0 / 10.3. Earlier ones rank eng10 first, then fail it and run eng8,
# so the lead engine alone does not say which runs.
THD_Q1_ENG10_RUNS_SINCE = 92800
# The classes whose unsplit launch trails that older eng8. On cc 10.3 it is slower than 9.30.0.39's for D64 GQA / MHA, which keep FROST.
THD_Q1_BEHIND_UNRUN_ENG10 = (
    ((10, 0), 64, "gqa"),
    ((10, 0), 64, "gqa_unpacked"),
    ((10, 0), 64, "mha"),
    ((10, 0), 128, "gqa"),
    ((10, 0), 128, "mha"),
    ((10, 3), 64, "gqa_unpacked"),
    ((10, 3), 128, "gqa"),
)


def _thd_q1_class_keys(classes):
    return frozenset(
        (THD_Q1_FAST_BACKEND_ROWS[cc], cc, dtype, (d, d), "q1", "thd", "none", False, group, off_tile)
        for cc, d, group in classes
        for dtype in ("bf16", "f16")
        for off_tile in (False, True)
    )


THD_Q1_BEHIND_FAST_BACKEND_KEYS = _thd_q1_class_keys(THD_Q1_BEHIND_FAST_BACKEND)
THD_Q1_BEHIND_UNRUN_ENG10_KEYS = _thd_q1_class_keys(THD_Q1_BEHIND_UNRUN_ENG10)
THD_Q1_ENG10_UNRUN_CCS = frozenset(cc for cc, _, _ in THD_Q1_BEHIND_UNRUN_ENG10)
# Paged THD one-row D64 classes FROST leads once the backend runs their lead eng10 (from PAGED_THD_Q1_ENG10_RUNS_SINCE): that eng10 is
# the paged regression of NVBug 7356621; drop these leads when it is fixed. Earlier backends rank eng10 but run eng8, and the classes
# keep their develop placement there.
PAGED_THD_Q1_ENG10_RUNS_SINCE = 92800
PAGED_THD_Q1_AHEAD_OF_ENG10 = frozenset(
    ("sdpa_fwd_prefill_sm100", cc, dtype, (64, 64), "q1", "paged", "none", False, group, off_tile)
    for cc, group, off_tile in (
        ((10, 0), "gqa_unpacked", True),
        ((10, 0), "gqa_unpacked", False),
        ((10, 0), "gqa_thd", False),
        ((10, 3), "gqa", True),
        ((10, 3), "gqa", False),
        ((10, 3), "gqa_unpacked", True),
        ((10, 3), "gqa_unpacked", False),
    )
    for dtype in ("bf16", "f16")
)
# Bounded THD (shape overrides) behind the backend's engine 9: that engine pays ~0.18 us per DECLARED batch entry whatever the
# live batch (a per-CTA prologue), FROST's multi-Q owner does not. From this declared batch FROST leads.
SM90_THD_OVERRIDE_LEAD_MIN_DECL_B = 256
SM90_THD_OVERRIDE_DECL_B_SLOW_ENGINES = (9,)
# ... and from this declared KV cache (FlashInfer's bound) at any declared batch: engine 9 also pays for the declared extents.
SM90_THD_OVERRIDE_LEAD_MIN_DECL_KV = 65536
# ... and when the declared KV cache is at least this many times the declared S_q (a chunked declaration), at any declared batch,
# up to this declared S_q (the one timed; the owner's slow regime is many query rows).
SM90_THD_OVERRIDE_LEAD_MIN_DECL_KV_PER_Q = 32
SM90_THD_OVERRIDE_CHUNK_MAX_DECL_S_Q = 128
# Behind engine 8 on these backend versions [lo, hi) FROST leads at every declared batch: an interim below the near-best bar.
SM90_THD_OVERRIDE_ENG8_BACKENDS = (92400, 92500)
# SM100 nonpaged D128 THD with shape overrides and no total-Q bound leads up to this declared S_q, on these GQA groups (module docstring).
SM100_THD_OVERRIDE_LEAD_MAX_DECL_S_Q = 128
SM100_THD_OVERRIDE_LEAD_GROUPS = (1, 4, 8)
SM90_BIAS_MIN_S_Q = 32  # biased dense d128 / d256: the smallest query length study sm90_bias_fwd_20261123 timed
D512_SWA_MIN_S_Q = 128  # d512 sliding-window prefill: measured from this query length ...
D512_SWA_MIN_KV = 1024  # ... and this cache length (B200 / H100 / Rubin 0.18-0.97, module docstring)

# SM107 half, dense d128 decode / verify WITH an attention sink on the shared SM100 bodies (the packed decode tile, or the
# packed cga2 prefill body once S_q x G > 128): issue #1472; the measured band is in the module docstring (216-SM cc 10.7,
# cuDNN 9.26.0.51 and 9.27.0.28, CUDA-graph replay, kernel time, round-robin arms, 2026-10-08).  Units are b * h_kv (one
# packed unit each) and KV tokens, never waves.
SM107_SINK_DECODE_MAX_S_Q = 16  # bottom-right causal verify rows measured (1 / 4 / 8 / 16)
SM107_SINK_DECODE_GROUPS = (4, 8, 16)  # the GQA groups measured (32/8, 64/8, 64/4); each divides the 128-row tile
SM107_SINK_DECODE_MIN_UNITS = 32  # b * h_kv from which the packed body beats the backend default at every measured KV
SM107_SINK_DECODE_KV_TOKENS = (1024, 16384)  # measured cache band (the backend declines s_q == 1 with a sink at any cache)

# SM107 half, PAGED dense-Q d256 decode (s_q == 1) on the Rubin d256 decode tile -- FlashInfer's cuDNN decode graph shape; the measured
# band is in the module docstring ("PAGED dense-Q d256 half decode": 212-SM cc 10.7 perf class, cuDNN 9.27.0, cudnn-frontend 1.32.0,
# CUDA-graph replay and eager, 2026-10-13).  Units are b * h_kv (one packed unit of the tile each) and the KV tokens the graph DECLARES.
SM107_PAGED_D256_DECODE_GROUPS = (4, 6, 8, 12, 16)  # the GQA groups measured (16/4, 24/4, 8/1, 24/2 + 12/1, 32/2 + 16/1); 32 (64/2) has its own band below
SM107_PAGED_D256_DECODE_MIN_UNITS = 4  # below the KV / wide-units arms, the 10-13 tokens-in-flight band applies from 4 units
# Re-measured 2026-11-17 (FE 9bdf9a8ab, module docstring): any unit count leads from this declared KV (1-3 units 0.35-0.88,
# 4-16 units 0.61-0.89), and 32+ units lead at any declared KV in the band (0.83-0.96 at 1k-2k); 4-16 units at <= 2k KV lose 1.15-1.69.
SM107_PAGED_D256_DECODE_MIN_KV = 4096
SM107_PAGED_D256_DECODE_WIDE_UNITS = 32
SM107_PAGED_D256_DECODE_MAX_UNITS = 512  # the band's largest column (b 128 x 4 KV heads); the tile still led 0.53-0.63 there
SM107_PAGED_D256_DECODE_MIN_KV_TOKENS_IN_FLIGHT = (
    2**16
)  # units * declared KV: every cell at or above it leads in both regimes (0.43-0.90); the 2**15 cells are mixed (0.78-1.79)
SM107_PAGED_D256_DECODE_KV_TOKENS = (1024, 131072)  # the declared-KV band measured
SM107_PAGED_D256_DECODE_PAGE_SIZES = (16, 32, 64)  # 16 on every geometry, 32 / 64 at 24/2 (0.43-0.85: the page size moved nothing); 128 unmeasured
# The same measurement's further band (module docstring, "A further band"): the tile strictly faster than the backend with margin in
# both regimes.  Group 32 (64/2: the 32-column tile in one unit) at s_q == 1: units and the declared KV as above, the floor one
# step higher (the 2**16 step holds the 8 x 8k eager parity cell).
SM107_PAGED_D256_G32_GEOMETRIES = ((64, 2),)  # the (h_q, h_kv) pair measured for group 32; a 32/1 graph is the same group but unmeasured -> TRAIL
SM107_PAGED_D256_G32_PAGE_SIZES = (16,)  # the page the 64/2 band and its f16 twin ran at; page 32 / 64 were measured on 24/2 only, not here
SM107_PAGED_D256_G32_MIN_UNITS = 4  # 2 units led only at the 128k endpoint (0.67): one column, not admitted
SM107_PAGED_D256_G32_MAX_UNITS = 256  # b 128 x 2 KV heads, the largest column measured at 64/2 (0.36-0.48 there)
SM107_PAGED_D256_G32_MIN_KV_TOKENS_IN_FLIGHT = 2**17  # every quotable cell at or above it leads in both regimes, 0.27-0.79; 2**16 holds a parity cell (1.00)

# SM100 per-tensor FP8 thresholds (prefill, s_q > 16).
FP8_D512_WIDE_Q_HEADS = 32  # d512 with >= 32 query heads wins at every measured cache (0.20-0.73 GPU, 0.20-0.91 eager)
FP8_MIN_KV_TOKENS = 1024  # below, a single-wave launch is host-bound: FROST's ~4 us extra submit cost loses eager 1.03-1.37
FP8_D192_MAX_Q_TILES = 64  # d192 chunks: 16-64 tiles win 0.34-0.90; 128 tiles lose 1.19-1.72
SM103_FP8_D192_LONG_CHUNK_MIN_S_Q = 512  # cc 10.3 causal d192 chunks from this many query tokens lead past FP8_D192_MAX_Q_TILES (B300)
SM103_FP8_D192_LONG_CHUNK_MIN_S_KV = 4096  # shorter KV caches retain the existing query-tile policy
FP8_D128_ANY_TILES_MAX_S_Q = 128  # d128 chunks with s_q <= 128 win at 64-512 tiles (0.21-0.68)
# _sm100_quant_window_square_leads (study sm100_quant_window_square_20261130): the measured box, then one bound per shipped class in
# its placement_table.FEATURES scalar (log2), halfway between train values
SM100_QUANT_WINDOW_KEYS = (128, 4096)  # window_left + 1; each square at least twice its window
SM100_QUANT_WINDOW_MIN_S = 1000
SM100_QUANT_WINDOW_MAX_HEADS = 128
SM100_FP8_WINDOW_D64_UNPACKED_MAX_TILES = 14.746
SM100_FP8_WINDOW_D64_MHA_MAX_KV = 13.775
SM100_FP8_WINDOW_D128_PACKED_MIN_COST = 33.0
SM100_MXFP8_WINDOW_D64_MHA_MIN_COST = 29.466
SM100_MXFP8_WINDOW_D128_PACKED_MIN_TILES = 11.275
SM100_FP8_DECODE_MIN_KV = 1024  # the measured decode caches: 4k / 64k grid, 1k-128k hold-out
# d512 MTP keeps the backend below both floors: one request of 8-32 query heads over a 256 / 1k cache loses 1.07-1.62, while
# 64 heads or 8 requests (0.12-0.69) and a 2k cache (0.43-0.89) win. Each floor sits halfway (log2) to the first win.
SM100_FP8_D512_MTP_FLOOR_HEADS = 45  # b * h_q
SM100_FP8_D512_MTP_FLOOR_KV = 1448
SM100_FP8_SINK_DECODE_MIN_KV_UNITS = 32  # d64 sink below 32 KV units, unsplit, full cache: s_q == 1 loses 1.20-1.23
# _sm100_fp8_decode_gap (study sm100_fp8_decode_gaps_20261118): each bound sits halfway between measured train values
SM100_FP8_GAP_MAX_GROUP = 16  # measured GQA groups 2-16
SM100_FP8_GAP_PAGE = 16  # measured page size
SM100_FP8_D64_WIN_UNPACKED_MAX_KV = 73728  # unpacked windowed d64 MTP / verify: 16k caches lead, 128k ones do not
SM100_FP8_D128_WIN_UNPACKED_MAX_S_Q = 12  # unpacked windowed d128: S_q 2-8 lead, 16 does not
SM100_FP8_D192_SINK_PACKED_MIN_TOKENS = 1616  # windowed d192 x 128 + sink: b * h_kv * keys per row
SM100_FP8_D192_SINK_UNPACKED_MIN_TOKENS = 1059
# Study sm100_fp8_decode_v3_20261122: below each floor a few KV units over a short window keep the backend
SM100_FP8_D128_WIN_PACKED_MIN_TOKENS = 1048  # windowed paged d128, packed: b * h_kv * keys per row
SM100_FP8_D192_PAGED_SINK_PACKED_MIN_UNITS = 24  # windowed paged d192 x 128 + sink, packed: b * h_kv
SM100_FP8_D192_PAGED_SINK_UNPACKED_MIN_TOKENS = 6464  # the same, unpacked (cc 10.0): b * h_kv * keys per row
SM103_FP8_D128_WIN_UNPACKED_MIN_UNITS = 12  # cc 10.3 windowed paged d128, unpacked: b * h_kv (study sm103_fp8_d128_win_unpacked_20261122)
# _sm100_fp8_paged_d128_decode_leads (study sm100_fp8_paged_d128_q1_refit_20261207), per (cc, O dtype; an FP16 O takes BF16's):
# the most KV units b * h_kv led, or None for any count.
SM100_FP8_PAGED_D128_Q1 = {
    ((10, 0), "FP8_E4M3"): 108,
    ((10, 0), "BFLOAT16"): None,
    ((10, 3), "FP8_E4M3"): 108,
    ((10, 3), "BFLOAT16"): None,
}
SM100_FP8_PAGED_D128_PAGES = (16, 32, 64)  # measured page sizes
FP8_SYNTH_KV_MIN_TILE_KV = 2**21  # S_kv off the KV tile, mask-free: Q tiles * s_kv from which FROST wins (0.41-0.89)
SM100_PAGED_GQA16_MAX_B = 4  # SM100 paged bf16 GQA prefill: measured batch range (module docstring)
SM100_PAGED_D128_PREFIX_MAX_B = 64  # SM100 paged bf16 d128 GQA prefix lead: measured bounds (module docstring)
SM100_PAGED_D128_PREFIX_Q = (1, 2048)  # declared S_q 1-15: study sm100_paged_short_declared_q_20261211, THD Q only
SM100_PAGED_D128_PREFIX_SHORT_MIN_KV = 2048  # S_q 1-15: the paged split envelopes' S_kv floor
SM100_PAGED_D128_PREFIX_MAX_KV = 131072
SM100_PAGED_D128_PREFIX_PAGES = (16, 32, 64, 128)
SM100_PAGED_D128_PREFILL_CCS = ((10, 0), (10, 3))  # the paged bf16 d128 GQA prefill / full-square leads: measured on both parts
# Paged full squares widened by study sm100_paged_full_prefill_20261112 (module docstring): d128 GQA 4 / 8 and d256 MHA.
SM100_PAGED_FULL_SQUARE_S = (512, 16384)
SM100_PAGED_FULL_SQUARE_PAGES = (16, 64)
SM100_PAGED_FULL_SQUARE_GQA_MAX_B = 32
SM100_PAGED_FULL_SQUARE_D256_MHA_MAX_B = 8
# Paged MHA prefixes (study paged_thd_mha_placement_20261127, module docstring): d256 at any measured S_q, d64 within one Q tile.
SM100_PAGED_MHA_PREFILL_MAX_B = 64
SM100_PAGED_MHA_PREFILL_MAX_HEADS = 64
SM100_PAGED_MHA_PREFILL_MAX_Q = 2048
SM100_PAGED_MHA_PREFILL_D64_MAX_Q = 128
SM100_PAGED_MHA_PREFILL_KV = (2048, 131072)
SM100_PAGED_MHA_PREFILL_PAGES = (16, 64, 128)
SM107_PAGED_GQA_MAX_B = 4  # Rubin paged bf16 GQA prefill chunks: measured batch range (module docstring)
SM107_PAGED_GQA_LONG_CHUNK_MAX_S_Q = 4096  # Rubin paged GQA long-prefix chunks: the measured query range ends here
SM107_PAGED_GQA_LONG_CHUNK_MIN_KV = 6144  # ... and the cache range starts here (module docstring)
SM107_FP8_TINY_MAX_KV = 128  # cc 10.7 FP8 d256 / d512: a single KV tile ...
SM107_FP8_TINY_MAX_Q_TILES = 8  # ... and at most 8 Q tiles is launch-bound; the backend keeps it
SM107_FP8_D128_CAUSAL_MAX_S_Q = 4096  # packed GQA bottom-right causal chunk up to this query length: 0.78-0.94
SM107_FP8_D128_MHA_MAX_S_Q = 512  # MHA cannot pack: past one 512-row Q tile it pads (q576-768: 1.28-1.87x)
SM107_FP8_D128_LONG_KV = 8192  # bottom-right causal chunk from this cache length: 0.04-0.97
SM107_FP8_D128_MIN_KV = 4096  # ... or from this length when the cache is at least
SM107_FP8_D128_KV_PER_Q = 64  # ... this many times the query length
SM107_FP8_D64_SINK_DECODE_MIN_UNITS = 32  # cc 10.7 FP8 d64 + sink, s_q == 1, no window, unsplit: 16 KV units lose 1.03-1.18, 32+ win
SM107_FP8_D64_SINK_MAX_WINDOW = 128  # ... with a window of at most this many keys: power-of-two groups from 32 units, 0.09-0.86
SM107_FP8_D128_MASKFREE_MAX_S_Q = 128  # mask-free chunk on the KV tile: 0.28-0.96
SM107_FP8_D192_GAP_MAX_GROUP = 16  # cc 10.7 FP8 dense d192 x 128 decode / verify: measured GQA groups 4-16
SM107_FP8_D192_MIN_KV = 1024  # ... and caches from 1k (2k-128k grid, 1k-128k holdout)
SM107_FP8_D192_PAGED_MIN_KV = 2048  # ... over page pools from 2k: a b 2, 1-head 1.7k cache (~14 us) lost 1.24x
SM107_D512_DENSE_Q1_MIN_KV = 2048  # cc 10.7 dense half d512 / D576 single-row decode leads from this cache (~20 us launches below)
SM107_FP8_D192_SINK_MIN_TOKENS = 3208  # ... with a window and a sink: b * h_kv * keys per row; the b 1 rows (~11 us) lose
SM107_FP8_PAGED_D128_MAX_GROUP = 16  # cc 10.7 FP8 paged d128 s_q == 1 leads for packed GQA groups up to this (the widest measured)
SM120_FP8_SHORT_KV = 512  # cc 12.x per-tensor FP8 d128 prefill at or below this cache: 0.81-1.19 on 13-60 us launches
SM120_FP8_MASKFREE_SHORT_KV = 1024  # ... mask-free at or below this cache: 0.93-1.16
SM120_FP8_PAGED_THD_HEAD_DIMS = (64, 128, 256)  # paged THD per-tensor FP8 head dims the ledger led ...
SM120_FP8_PAGED_THD_MIN_S_Q = 16  # ... from this longest query; shorter THD batches were not measured
SM120_FP8_PAGED_THD_MIN_KV = 1024  # ... over at least this longest cache ...
SM120_FP8_PAGED_THD_PAGES = (16, 32, 64)  # ... on these page sizes
SM120_PAGED_DENSE_Q_HEAD_DIMS = (64, 128)  # cc 12.x half dense-query paged prefill head dims the study led ...
SM120_PAGED_DENSE_Q_PAGES = (16, 32, 64)  # ... on these page sizes ...
SM120_PAGED_DENSE_Q_MIN_KV = 1024  # ... over declared caches from this ...
SM120_PAGED_DENSE_Q_MAX_KV = 65536  # ... up to this
SM120_PAGED_DENSE_Q_D128_MIN_S_Q = 256  # d128 leads from this query length (shorter ran up to 1.65x)
SM120_PAGED_DENSE_Q_TILE = 64  # leads while b * h_q query tiles of this many rows fit one wave of SMs
SM120_LATER_PARTS_D512 = (512, 512)  # the SM80 later-parts body leads cc 12.0 causal bf16 GQA THD prefill of this width ...
SM120_LATER_PARTS_D512_CC = (12, 0)  # ... on this compute capability ...
SM120_LATER_PARTS_D512_PAGES = (16, 32, 64)  # ... over these page sizes ...
SM120_LATER_PARTS_D512_MIN_S_Q = 128  # ... from this query length (the study's shortest)
SM120_PAGED_MTP_D192 = (192, 192)  # padded D192 MTP rows (2-16) past the decode tile lead ...
SM120_PAGED_MTP_D192_PAGES = (16, 32, 64)  # ... on these page sizes ...
SM120_PAGED_MTP_D192_MIN_KV = 1024  # ... over at least this many keys ...
SM120_PAGED_MTP_D192_MIN_UNITS = 16  # ... once b * h_kv reaches this (fewer ran up to 1.31x)
SM120_FP8_PAGED_SINK_HEADS = (64, 64)  # paged per-tensor FP8 decode / MTP with a sink leads at this width
SM120_FP8_SINK_SHORT_WINDOW = 383  # cc 12.x FP8 d64 with a sink: a left window of at most this many keys (cuDNN length) ...
SM120_FP8_SINK_SHORT_WINDOW_MAX_S_Q = 4  # ... past the MTP rows trails: 96-128 ran up to 1.33x, 384 is the first measured win


def _q_tiles(facts) -> int:
    return facts.b * facts.h_q * -(-facts.s_q // 128)


def _sm107_dense_chunk(facts) -> bool:
    """Rubin dense bf16 / f16 causal bottom-right chunk (S_q < S_kv, no THD, page, sink or window) that leads at any launch size (module
    docstring): d64; d128 GQA within one Q tile; d256 over a cache of at least SM107_DENSE_D256_CHUNK_MIN_KV_PER_Q x S_q."""
    if not (
        facts.device_cc == (10, 7)
        and not (facts.thd or facts.has_paged_kv or facts.has_sink or facts.right_band_widening)
        and facts.window_left is None
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and facts.causal
        and facts.bottom_right
        and 1 <= facts.b <= SM107_DENSE_CHUNK_MAX_B
        and facts.h_kv > 0
        and facts.h_q % facts.h_kv == 0
        and facts.h_q <= SM107_DENSE_CHUNK_MAX_HEADS
        and DECODE_SHAPED_MAX_S_Q < facts.s_q < facts.s_kv
        and facts.s_q <= SM107_DENSE_CHUNK_MAX_S_Q
        and SM107_DENSE_CHUNK_KV[0] <= facts.s_kv <= SM107_DENSE_CHUNK_KV[1]
    ):
        return False
    shape = (facts.d_qk, facts.d_v)
    if shape == (64, 64):
        return True
    if shape == (128, 128):
        return facts.h_q != facts.h_kv and facts.s_q <= SM107_DENSE_D128_CHUNK_MAX_S_Q
    return shape == (256, 256) and facts.s_kv >= SM107_DENSE_D256_CHUNK_MIN_KV_PER_Q * facts.s_q


def _d512_thd_prefill(facts) -> bool:
    """Nonpaged BF16 THD self-attention prefill at exact d512 inside the measured box (module docstring)."""
    return (
        facts.thd
        and not (facts.has_paged_kv or facts.mixed_qkv_ragged)
        and facts.dtype == cudnn.data_type.BFLOAT16
        and (facts.d_qk, facts.d_v) == (512, 512)
        and _thd_declared_without_prefix(facts)
        and facts.s_q >= D512_THD_PREFILL_MIN_S_Q
        and facts.h_kv > 0
        and facts.h_q % facts.h_kv == 0
        and facts.h_q // facts.h_kv <= D512_THD_PREFILL_MAX_GROUP
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening or facts.has_epilogue_gate or facts.has_bias or facts.has_dropout)
        and facts.b <= D512_THD_PREFILL_MAX_BATCH.get(facts.device_cc, 0)
    )


def _d512_swa(facts) -> bool:
    """Dense causal sliding window at exact d512 (DeepSeek-V4's SWA MQA core), inside the measured box (module docstring)."""
    return (
        (facts.d_qk, facts.d_v) == (512, 512)
        and facts.causal
        and not (facts.thd or facts.has_paged_kv or facts.has_sink or facts.right_band_widening)
        and facts.s_q >= D512_SWA_MIN_S_Q
        and facts.s_kv >= D512_SWA_MIN_KV
    )


TRAIL_ONLY_ROWS = frozenset(
    {
        "sdpa_fwd_prefill_sm80",
        "sdpa_fwd_sm80_f16_k_prefetch",
        "sdpa_fwd_sm80_d256_kv_prefetch",
        "sdpa_fwd_sm80_wide_cooperative",
        "sdpa_fwd_prefill_sm80_later_parts",
        "sdpa_fwd_sm100_d256_mxfp8_single_q",
        "sdpa_fwd_sm100_d128_mxfp8_multi_q",
        "sdpa_fwd_sm100_d192_mxfp8_multi_q",
        "sdpa_fwd_sm100_d512_mxfp8_slice_recompute",
        "sdpa_fwd_sm100_d512_mxfp8_retained_p",
        "sdpa_fwd_sm107_shared_swap_ab",
    }
)
"""Default-offered rows with no hand-written lead shard: offered after the backend's block, so they serve a graph only when
the backend declines it (a fallback), unless a generated ``placement_table`` entry leads the graph. An SM80
implementation engine inherits its row's policy; an SM100 MXFP8 owner resolves to its opt-in row, which :func:`place` trails."""


def place(spec, facts, knobs=None) -> str:
    """``LEAD`` or ``TRAIL`` for the row ``spec`` serving ``facts`` (see the module docstring).

    Keyed by the row's name: the SM100, SM120 and SM90 f16/bf16 rows and the SM100 FP8 row each use
    their measured shard table. The SM107 half row leads for a selected native THD split,
    qualified packed paged prefill, the measured dense shards, or dense d128 decode / verify with an
    attention sink inside its measured band; the SM107 MXFP8 row leads on exact cc 10.7 for every graph it
    admits (a ranking hold, module docstring); the SM107 per-tensor FP8 row leads at d256 / d512 on exact
    cc 10.7 (module docstring); the SM120 per-tensor FP8 row leads outside its short-cache d128 prefill band and
    the SM120 MXFP8 row leads everywhere (the backend has no MXFP8 SDPA on cc 12.x). ``TRAIL_ONLY_ROWS`` (SM80, the
    SM100 MXFP8 explicit owners) and the opt-in SM100 MXFP8 row rank after the backend.

    A measured entry in ``cudnn.sdpa.placement_table`` (generated from a frozen sweep) answers first; the hand-written
    rules below decide every graph the table has no entry for."""
    from cudnn.sdpa import placement_table
    from .kernels.sm100.d256_f16_contract import IMPLEMENTATIONS
    from .kernels.sm100.d512_f16_contract import IMPLEMENTATIONS as WIDE_IMPLEMENTATIONS
    from .kernels.sm100.d512_fp8_role_split.contract import NAME as D512_FP8_ROLE_SPLIT, LEGACY_ROW as FP8_LEGACY_ROW
    from .kernels.sm100.d256_mxfp8_single_q.contract import NAME as D256_MXFP8_SINGLE_Q, LEGACY_ROW as MXFP8_LEGACY_ROW
    from .kernels.sm100.d256_fp8_single_q.contract import NAME as D256_FP8_SINGLE_Q
    from .kernels.sm100.d192_fp8_multi_q.contract import NAME as D192_FP8_MULTI_Q
    from .kernels.sm100.d128_fp8_multi_q.contract import NAME as SMALL_FP8_MULTI_Q
    from .kernels.sm100.d128_fp8_dual_kv.contract import NAME as SMALL_FP8_DUAL_KV
    from .kernels.sm100.d128_fp8_swap_ab.contract import NAME as SMALL_FP8_SWAP_AB
    from .kernels.sm100.d192_f16_multi_q.contract import NAME as D192_HALF_MULTI_Q
    from .kernels.sm100.d128_f16_single_q.contract import NAME as HALF_SINGLE_Q
    from .kernels.sm100.d128_f16_multi_q.contract import NAME as SMALL_HALF_MULTI_Q
    from .kernels.sm100.d64_f16_quadrant.contract import NAME as HALF_QUADRANT
    from .kernels.sm100.d256_f16_contract import SWAP_AB as HALF_SWAP_AB
    from .kernels.sm100.small_half_contract import in_domain as in_small_half_domain

    from .kernels.sm120.d512_f16_paired.contract import NAME as SM120_D512_PAIRED, LEGACY_ROW as SM120_LEGACY_ROW

    if _sm100_dense_override_hold(facts):
        return LEAD
    if _sm80_dense_override_leads(spec, facts):
        return LEAD
    if _device_scale_guarded_lead(spec, facts):
        return LEAD
    if _runtime_scale_behind_backend(spec, facts):
        return TRAIL
    if _sm107_divisor_lead(spec, facts):
        return LEAD
    from .kernels.sm90.f16_three_wg import contract as sm90_three_wg

    if spec.name in (sm90_three_wg.LEGACY_ROW, sm90_three_wg.NAME):
        decode = _sm90_paged_thd_decode(spec.capabilities, facts)
        if decode is not None:
            return decode

    # Studies for an explicit implementation take precedence over inherited
    # placement, including a measured TRAIL and non-default legal variants.
    if (
        _sm100_paged_d192x128_behind_fast_backend(facts)
        or _thd_q1_behind_fast_backend(facts)
        or _sm100_paged_unpacked_behind_fast_backend(facts)
        or _sm100_window_decode_single_q_trails(facts)
    ):
        return TRAIL
    if _paged_thd_q1_ahead_of_eng10(spec, facts):
        return LEAD
    if _sm120_paged_body_split_lead(spec, facts):
        return LEAD
    if _sm100_d512_swap_ab_decode_lead(spec, facts):
        return LEAD
    if _sm100_d192_swap_ab_decode_lead(spec, facts):
        return LEAD
    if _sm100_thd_override_short_q_lead(spec, facts):
        return LEAD
    measured = placement_table.lookup(spec.name, facts)
    if measured is not None:
        return LEAD if measured else TRAIL

    if in_small_half_domain(facts) and spec.capabilities.implementation in (SMALL_HALF_MULTI_Q, HALF_SINGLE_Q, HALF_QUADRANT, HALF_SWAP_AB):
        if knobs is None:
            return TRAIL
        from .heuristics import select_sm100_small_half_geometry

        selected = select_sm100_small_half_geometry(facts, replace(knobs, tile_m=128))
        if selected.implementation != spec.capabilities.implementation or selected.query_tile != knobs.tile_m:
            return TRAIL
        spec = sm100_legacy_policy_spec()

    if spec.capabilities.implementation in IMPLEMENTATIONS:
        # Preserve the frozen parent's placement only for the implementation
        # and geometry its central policy selects. This is a behavior mapping,
        # not new performance evidence for every legal variant of either row.
        # An explicitly requested alternative has no inherited LEAD claim.
        if knobs is None:
            return TRAIL
        from .heuristics import select_sm100_d192_half_geometry, select_sm100_d256_geometry, sm100_d192_swap_ab_geometry

        if sm100_d192_swap_ab_geometry(facts, knobs.pack_gqa) is not None:
            # D192 / V128 on the swap-AB tile keeps the D192 class's placement (the multi-Q body's verdict).
            selected = select_sm100_d192_half_geometry(facts, knobs)
        else:
            selected = select_sm100_d256_geometry(facts, knobs.pack_gqa)
        if selected.implementation != spec.capabilities.implementation or selected.query_tile != knobs.tile_m:
            return TRAIL
        spec = sm100_legacy_policy_spec()

    from .kernels.sm107 import d512_half_contract as sm107_wide_half
    from .kernels.sm107 import small_half_contract as sm107_small, mid_half_contract as sm107_mid, shared_half_contract as sm107_shared

    if spec.capabilities.implementation in sm107_small.IMPLEMENTATIONS | sm107_mid.IMPLEMENTATIONS | sm107_shared.IMPLEMENTATIONS:
        if knobs is None:
            return TRAIL
        from .engines import select_sm107_half_geometry

        selected = select_sm107_half_geometry(facts, knobs)
        if selected.implementation != spec.capabilities.implementation or selected.query_tile != knobs.tile_m:
            return TRAIL
        spec = sm100_legacy_policy_spec(sm107_shared.LEGACY_ROW)

    if spec.capabilities.implementation in sm107_wide_half.IMPLEMENTATIONS:
        if knobs is None:
            return TRAIL
        from .implementation_selection import select_sm107_d512_geometry

        selected = select_sm107_d512_geometry(facts, knobs)
        if selected.implementation != spec.capabilities.implementation or selected.query_tile != knobs.tile_m:
            return TRAIL
        spec = sm100_legacy_policy_spec(sm107_wide_half.LEGACY_ROW)

    if spec.capabilities.implementation in WIDE_IMPLEMENTATIONS:
        if knobs is None:
            return TRAIL
        from .heuristics import select_sm100_d512_geometry

        selected = select_sm100_d512_geometry(facts, knobs)
        if selected.implementation != spec.capabilities.implementation or selected.query_tile != knobs.tile_m:
            return TRAIL
        spec = sm100_legacy_policy_spec()

    from .kernels.sm100.d128_mxfp8_multi_q.contract import NAME as SMALL_MXFP8
    from .kernels.sm100.d192_mxfp8_multi_q.contract import NAME as MID_MXFP8

    if spec.capabilities.implementation in (D256_MXFP8_SINGLE_Q, SMALL_MXFP8, MID_MXFP8):
        spec = sm100_legacy_policy_spec(MXFP8_LEGACY_ROW)

    from .kernels.sm100.d256_fp8_single_q.contract import in_domain as in_d256_fp8_domain

    d256_swap = spec.capabilities.implementation == SMALL_FP8_SWAP_AB and in_d256_fp8_domain(facts)
    if d256_swap and knobs is None:
        return TRAIL
    if (d256_swap or spec.capabilities.implementation == D256_FP8_SINGLE_Q) and knobs is not None:
        # The D256 FP8 selector (select_sm100_d256_fp8_geometry) names one of the two bodies per knob set; the other body's row trails.
        from .heuristics import select_sm100_d256_fp8_geometry

        if select_sm100_d256_fp8_geometry(facts, replace(knobs, tile_m=128, swap_ab=None)).implementation != spec.capabilities.implementation:
            return TRAIL
        spec = sm100_legacy_policy_spec(FP8_LEGACY_ROW)

    if spec.capabilities.implementation in (D512_FP8_ROLE_SPLIT, D256_FP8_SINGLE_Q, D192_FP8_MULTI_Q):
        spec = sm100_legacy_policy_spec(FP8_LEGACY_ROW)

    from .kernels.sm107.d512_fp8_role_split import contract as sm107_d512_fp8
    from .kernels.sm107.d192_fp8_multi_q import contract as sm107_d192_fp8
    from .kernels.sm107.d256_fp8_single_q import contract as sm107_d256_fp8
    from .kernels.sm107.d128_fp8_multi_q import contract as sm107_small_fp8
    from .kernels.sm107.d128_fp8_swap_ab import contract as sm107_swap_fp8

    if spec.capabilities.implementation in (sm107_d512_fp8.NAME, sm107_d192_fp8.NAME, sm107_d256_fp8.NAME, sm107_small_fp8.NAME, sm107_swap_fp8.NAME):
        spec = sm100_legacy_policy_spec(sm107_d512_fp8.LEGACY_ROW)

    if spec.capabilities.implementation in (D192_HALF_MULTI_Q, HALF_SINGLE_Q):
        if knobs is None:
            return TRAIL
        from .heuristics import select_sm100_d192_half_geometry

        selected = select_sm100_d192_half_geometry(facts, knobs)
        if selected.implementation != spec.capabilities.implementation:
            return TRAIL
        spec = sm100_legacy_policy_spec()

    if spec.capabilities.implementation in (SMALL_FP8_MULTI_Q, SMALL_FP8_DUAL_KV, SMALL_FP8_SWAP_AB):
        if knobs is None:
            return TRAIL
        from .heuristics import select_sm100_small_fp8_geometry
        from .engines import effective_swap_abs

        policy = sm100_legacy_policy_spec(FP8_LEGACY_ROW)
        legacy_knobs = replace(knobs, tile_m=128, swap_ab=None)
        if spec.capabilities.implementation == SMALL_FP8_SWAP_AB and effective_swap_abs(policy.capabilities, facts, legacy_knobs):
            legacy_knobs = replace(legacy_knobs, swap_ab=1)
        selected = select_sm100_small_fp8_geometry(facts, legacy_knobs)
        if selected.implementation != spec.capabilities.implementation:
            return TRAIL
        spec = policy

    if spec.capabilities.implementation == SM120_D512_PAIRED:
        spec = sm100_legacy_policy_spec(SM120_LEGACY_ROW)

    from .kernels.sm120.d512_fp8_paired import contract as fp8_wide
    from .kernels.sm120.d512_mxfp8_paired import contract as mxfp8_wide

    for wide in (fp8_wide, mxfp8_wide):
        if spec.capabilities.implementation == wide.NAME:
            spec = sm100_legacy_policy_spec(wide.LEGACY_ROW)

    from .kernels.sm120 import half_exact_contract as sm120_half

    sm120_plan = None
    if spec.capabilities.implementation in sm120_half.IMPLEMENTATIONS:
        sm120_plan = spec
        spec = sm100_legacy_policy_spec(sm120_half.LEGACY_ROW)

    from .kernels.sm90.d64_f16_one_wg import contract as sm90_d64
    from .kernels.sm90.f16_three_wg import contract as sm90_three_wg
    from .kernels.sm90.d128_f16_multi_q import contract as sm90_d128
    from .kernels.sm90.d192x128_f16_multi_q import contract as sm90_d192_128

    if spec.capabilities.implementation in (sm90_d64.NAME, sm90_three_wg.NAME, sm90_d128.NAME, sm90_d192_128.NAME):
        spec = sm100_legacy_policy_spec(sm90_d64.LEGACY_ROW)

    from .kernels.sm100 import d512_mxfp8_contract as d512_mxfp8

    if spec.capabilities.implementation in d512_mxfp8.IMPLEMENTATIONS:
        spec = sm100_legacy_policy_spec(d512_mxfp8.LEGACY_ROW)

    from .kernels.sm107 import mxfp8_contract as sm107_mxfp8

    if spec.capabilities.implementation in sm107_mxfp8.IMPLEMENTATIONS:
        spec = sm100_legacy_policy_spec(sm107_mxfp8.LEGACY_ROW)

    from .kernels.sm80 import half_flavor_contract as sm80_half

    if spec.capabilities.implementation in sm80_half.IMPLEMENTATIONS:
        spec = sm100_legacy_policy_spec(sm80_half.LEGACY_ROW)

    from .kernels.sm120 import quantized_general_contract as sm120_quant_general

    if spec.capabilities.implementation in sm120_quant_general.IMPLEMENTATIONS:
        spec = sm100_legacy_policy_spec(sm120_quant_general.explicit_geometry(spec.capabilities.implementation, None).lowering_row_name)

    if facts.causal and not facts.bottom_right and facts.s_q == facts.s_kv:
        # A square causal mask covers the same tiles from either corner (placement_table.class_key reads it the same way);
        # a shallow copy, as dataclasses.replace re-runs every field's init.
        facts = copy.copy(facts)
        object.__setattr__(facts, "bottom_right", True)
    from .heuristics import holding_plan

    # propose's own first plan: the class key reads this launch instead of re-running recommend.
    held = holding_plan(facts, sm120_plan, knobs) if sm120_plan is not None and knobs is not None else nullcontext()
    with held:
        if _sm107_divisor_lead(spec, facts):
            return LEAD
        if spec.name == "sdpa_fwd_prefill_sm90" and _sm90_multi_q_d256_lead(facts):
            return LEAD
        if (
            _sm100_paged_d192x128_behind_fast_backend(facts)
            or _thd_q1_behind_fast_backend(facts)
            or _sm100_paged_unpacked_behind_fast_backend(facts)
            or _sm100_window_decode_single_q_trails(facts)
        ):
            return TRAIL
        if _paged_thd_q1_ahead_of_eng10(spec, facts):
            return LEAD
        if _sm120_paged_body_split_lead(spec, facts):
            return LEAD
        measured = placement_table.lookup(spec.name, facts)
        if measured is not None:
            return LEAD if measured else TRAIL
        if spec.name == "sdpa_fwd_prefill_sm107":
            return _place_sm107_f16(spec.capabilities, facts, knobs=knobs)
        if spec.name == "sdpa_fwd_prefill_sm107_mxfp8":
            return _place_sm107_mxfp8(spec.capabilities, facts)
        if spec.name == "sdpa_fwd_prefill_sm100":
            from .kernels.sm100.d256_f16_contract import in_pilot_domain
            from .kernels.sm100.d512_f16_contract import in_domain as in_wide_half_domain
            from .kernels.sm100.d192_half_contract import in_domain as in_d192_half_domain

            if in_pilot_domain(facts) or in_wide_half_domain(facts) or in_d192_half_domain(facts) or in_small_half_domain(facts):
                # Historical study queries can still use the old row name. Its
                # class and hand-rule fallback must use the same policy domain.
                spec = sm100_legacy_policy_spec()
            return _place_sm100_f16(spec.capabilities, facts, knobs=knobs)
        if spec.name == "sdpa_fwd_prefill_sm120":
            return _place_sm120_f16(spec.capabilities, facts)
        if spec.name == "sdpa_fwd_prefill_sm90":
            return _place_sm90_f16(spec.capabilities, facts)
        if spec.name == "sdpa_fwd_prefill_sm100_fp8":
            return _place_sm100_fp8(spec.capabilities, facts, knobs)
        if spec.name == "sdpa_fwd_prefill_sm107_fp8":
            return _place_sm107_fp8(spec.capabilities, facts, knobs)
        if spec.name == "sdpa_fwd_prefill_sm120_fp8":
            return _place_sm120_fp8(facts)
        if spec.name == "sdpa_fwd_sm90_d128_fp8":
            # The backend serves SM90 FP8 with FP8 O only, and runs it faster; a half O has no backend plan.
            return TRAIL if facts.dtype_o in (cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2) else LEAD
        if spec.name == "sdpa_fwd_prefill_sm120_mxfp8":
            return LEAD  # the backend declines MXFP8 SDPA on cc 12.x ("only supported on Blackwell Data Center")
        if spec.name == MXFP8_LEGACY_ROW and _sm100_quant_window_square_leads(spec.capabilities, facts, mxfp8=True):
            return LEAD
        if spec.name == "sdpa_fwd_prefill_sm80_later_parts" and _sm120_later_parts_d512_thd_lead(facts):
            return LEAD
        if spec.name in TRAIL_ONLY_ROWS or spec.name == MXFP8_LEGACY_ROW:
            return TRAIL
        return LEAD


def _d128_one_decode_tile_wave(caps: Capabilities, facts) -> bool:
    """Causal dense d64/d128 prefill whose decode-tile launch fits one wave (heuristics.d128_dense_waves), sink or not.

    B200 / B300 / cc 10.7, cuDNN 9.27, 2026-10-09 (issue #1518): the first FROST plan ran 0.03-0.88 of the backend's, warm and
    cold, on all 146 qualifying cases (79 A/B, 67 candidate audit); windows and right bands were not measured."""
    from .heuristics import d128_dense_waves

    if facts.s_q <= DECODE_SHAPED_MAX_S_Q or not facts.causal or facts.window_left is not None or facts.right_band_widening:
        return False
    waves = d128_dense_waves(caps, facts)
    return waves is not None and waves[0] == 1


def _sm107_paged_d256_decode_tile_leads(caps: Capabilities, facts) -> bool:
    """Paged dense-Q d256 single-row decode on the Rubin d256 decode tile inside its measured bands (module docstring, "PAGED dense-Q
    d256 half decode" and "A further band"): a measured GQA group packed whole onto the tile (``engines.d256_decode_tile_selected`` --
    half inputs, dense queries, the (256, 256) flavor, no pre-folded scale), a page pool of a measured page size in either in-page
    layout (both measured: the token-major band and the head-major 24/2 chunk; the group-32 cells ran on the token-major pool),
    per-request KV lengths (the padding mask every band cell carried), no window / sink / Stats / gate, and one of the two bands --
    both the frontier CUDA-graph replay and eager share (the MTP rows are the generated table's, study sm107_paged_mtp_20261110):

    * ``s_q == 1``, no mask, groups ``SM107_PAGED_D256_DECODE_GROUPS``: ``SM107_PAGED_D256_DECODE_MIN_UNITS <= b * h_kv <=
      SM107_PAGED_D256_DECODE_MAX_UNITS``, the declared KV inside ``SM107_PAGED_D256_DECODE_KV_TOKENS`` and ``units * KV >=
      SM107_PAGED_D256_DECODE_MIN_KV_TOKENS_IN_FLIGHT`` tokens in flight;
    * ``s_q == 1``, no mask, the measured group-32 geometry ``SM107_PAGED_D256_G32_GEOMETRIES`` (64/2 -- a 32/1 graph is the same
      group but unmeasured) at ``SM107_PAGED_D256_G32_PAGE_SIZES`` (16): ``SM107_PAGED_D256_G32_MIN_UNITS <= units <=
      SM107_PAGED_D256_G32_MAX_UNITS``, the same declared-KV band, ``units * KV >= SM107_PAGED_D256_G32_MIN_KV_TOKENS_IN_FLIGHT``."""
    if facts.s_q != 1 or not (facts.has_paged_kv and facts.padded and facts.h_kv > 0 and facts.h_q % facts.h_kv == 0):
        return False
    group = facts.h_q // facts.h_kv
    if facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
        return False
    if facts.window_left is not None or facts.right_band_widening or facts.has_sink or facts.wants_stats or facts.has_epilogue_gate:
        return False
    units = facts.b * facts.h_kv
    if facts.causal or facts.page_size not in SM107_PAGED_D256_DECODE_PAGE_SIZES or not d256_decode_tile_selected(caps, facts, group):
        return False
    if _selected_d_shape(caps, facts) != (256, 256):
        # The bands were measured on D256 graphs; a D192/V128 graph on the same tile is placed by the table.
        return False
    kv_lo, kv_hi = SM107_PAGED_D256_DECODE_KV_TOKENS
    if not kv_lo <= facts.s_kv <= kv_hi:
        return False
    if group in SM107_PAGED_D256_DECODE_GROUPS:
        if units > SM107_PAGED_D256_DECODE_MAX_UNITS:
            return False
        if facts.s_kv >= SM107_PAGED_D256_DECODE_MIN_KV or units >= SM107_PAGED_D256_DECODE_WIDE_UNITS:
            return True
        return units >= SM107_PAGED_D256_DECODE_MIN_UNITS and units * facts.s_kv >= SM107_PAGED_D256_DECODE_MIN_KV_TOKENS_IN_FLIGHT
    if (facts.h_q, facts.h_kv) in SM107_PAGED_D256_G32_GEOMETRIES and facts.page_size in SM107_PAGED_D256_G32_PAGE_SIZES:
        return SM107_PAGED_D256_G32_MIN_UNITS <= units <= SM107_PAGED_D256_G32_MAX_UNITS and units * facts.s_kv >= SM107_PAGED_D256_G32_MIN_KV_TOKENS_IN_FLIGHT
    return False


def _sm107_dense_d256_decode_leads(caps: Capabilities, facts) -> Optional[bool]:
    """Whether the Rubin row leads a bf16 / f16 dense d256 GQA single-row decode on its decode tile (module docstring), None outside that
    class: the graphs sm107_decode_q1_20261112's retired d256 entries answered (``placement_table.class_key`` (256, 256) ``q1``
    dense, no mask, no sink, ``gqa``, on and off the tile). The split is the planner's leading one for an eager caller, the plan the
    study timed, so a CUDA-graph replay hint (whose captured split can be larger) does not move the verdict."""
    from cudnn.sdpa import placement_table
    from .heuristics import _split_points

    key = placement_table.class_key("sdpa_fwd_prefill_sm107", facts)
    if key is None or key[2] not in ("bf16", "f16") or key[3:9] != ((256, 256), "q1", "dense", "none", False, "gqa"):
        return None
    group = facts.h_q // facts.h_kv
    if not d256_decode_tile_selected(caps, facts, group):
        return None
    split = _split_points(caps, replace(facts, cuda_graph_replay=False), None, None, None, pack_g=group)[0]
    return facts.b * (facts.h_q // group) * split >= SM107_D256_DECODE_MIN_CTAS


def _sm107_paged_gqa_prefill(facts) -> bool:
    """Rubin paged bf16 / f16 d128 GQA prefill, page 16, head-major in-page K (module docstring): GQA 4 / 8 / 16 bottom-right
    chunks on exact or bounded (``shape_overrides``) declarations, and on full causal squares."""
    group = facts.h_q // facts.h_kv if facts.h_kv and facts.h_q % facts.h_kv == 0 else 0
    common = (
        facts.has_paged_kv
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and (facts.d_qk, facts.d_v) == (128, 128)
        and 1 <= facts.b <= SM107_PAGED_GQA_MAX_B
        and facts.page_size == 16
        and facts.causal
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening)
        and facts.k_t is not None
        and facts.k_t.get_stride()[2] < facts.k_t.get_stride()[1]
    )
    if not common or group not in (4, 8, 16):
        return False
    long_chunk = 1024 < facts.s_q <= SM107_PAGED_GQA_LONG_CHUNK_MAX_S_Q and SM107_PAGED_GQA_LONG_CHUNK_MIN_KV <= facts.s_kv
    chunk = (
        facts.bottom_right
        and 128 < min(facts.s_q, facts.max_total_seq_len_q or facts.s_q)
        and (facts.s_q <= 1024 or long_chunk)
        and 2048 <= facts.s_kv <= 32768
    )
    square = facts.s_q == facts.s_kv and 768 <= facts.s_q <= 8192
    return chunk or square


def _sm90_multi_q_d256_lead(facts) -> bool:
    """The SM90 row's D256 multi-Q geometry leads its domain (config_sm90.multi_q_d256_lead) ahead of the table: the
    table's d256 chunk entries were fitted on the three-warpgroup body, before this geometry ran unpinned."""
    from cudnn.sdpa.fwd.config_sm90 import multi_q_d256_lead

    return multi_q_d256_lead(facts)


def _sm107_divisor_lead(spec, facts) -> bool:
    """Whether the Rubin row leads ``facts`` from the class its group had before the row packed it whole: a group that does not
    divide the tile keeps the FROST answers that class measured (placement_table.divisor_pack_key)."""
    from cudnn.sdpa import placement_table

    previous = placement_table.divisor_pack_key(spec.name, facts)
    return previous is not None and _sm107_verdict(spec.capabilities, facts, previous) == LEAD


def _sm107_verdict(caps: Capabilities, facts, key) -> str:
    """The Rubin row's verdict with ``facts`` read in class ``key``: its measured entry, else the hand rules."""
    from cudnn.sdpa import placement_table

    measured = placement_table.lookup("sdpa_fwd_prefill_sm107", facts, key)
    if measured is not None:
        return LEAD if measured else TRAIL
    return _place_sm107_f16(caps, facts, key)


def _place_sm107_f16(caps: Capabilities, facts, key=None, knobs=None) -> str:
    from cudnn.sdpa import placement_table
    from .heuristics import _prefer_paged_d256_lpt, nonpaged_thd_split_choice, paged_d256_prefix_launch, paged_thd_split_choice

    if facts.device_cc != (10, 7):
        return TRAIL
    key = placement_table.class_key("sdpa_fwd_prefill_sm107", facts) if key is None else key
    if key is not None and key[3:10] == ((128, 128), "mtp", "paged", "window", False, "gqa", False):
        # sm107_d128_window_mtp_v4_20261118: FROST 0.32 of the default across windows 128-4096 (holdout 38 changed at 0.442, worst
        # 1.037); long caches keep the backend where FROST lost (up to 1.35) or sat within the boards' ~15% gap. f16 follows
        # (f16_transfer_rubin_gen3_20261129).
        units, tiles = facts.b * facts.h_kv, -(-facts.window_left // 128)
        lo, hi = SM107_D128_WINDOW_MTP_UNITS_BAND
        band = (lo <= units <= hi and tiles <= 8) or (tiles <= SM107_D128_WINDOW_MTP_NEAR_PARITY_TILES and facts.s_q >= 4 and units <= hi)
        return TRAIL if facts.s_kv >= SM107_D128_WINDOW_MTP_MIN_KV and band else LEAD
    if key is not None and key[3:10] in (
        ((128, 128), "mtp", "paged", "window", False, "gqa_unpacked", False),
        ((128, 128), "verify", "paged", "window", False, "gqa_partial", False),
    ):
        # sm107_d128_window_unpacked_v2_20261118: few units over a wide window ran FROST 0.49-0.65 of the backend (ripple_swa-tp8:
        # 10/1, b 1, window 1024); holdout 26 changed at 0.461, worst 0.941. Elsewhere the class keeps the hand rule. f16 follows
        # (f16_transfer_rubin_gen3_20261129).
        if facts.b * facts.h_kv <= SM107_D128_WINDOW_UNPACKED_MAX_UNITS and -(-facts.window_left // 128) >= SM107_D128_WINDOW_UNPACKED_MIN_TILES:
            return LEAD
    d256_decode = _sm107_dense_d256_decode_leads(caps, facts)
    if d256_decode is not None:
        return LEAD if d256_decode else TRAIL
    # Dense d128 half decode / verify with an attention sink (issue #1472): the legs that lower onto the shared SM100 bodies
    # (engines.rubin_dense_d128_shared_leg -- dense, the (128, 128) flavor incl. the d64 envelope, no pre-folded scale),
    # packed over a measured GQA group, so the default plan is the packed decode tile (S_q x G <= 128) or the packed cga2
    # prefill body above it.  LEAD only inside the measured band (module docstring); the backend declines s_q == 1 with a
    # sink, so the decode arm names the row's own default there.
    if (
        rubin_dense_d128_shared_leg(caps, facts)
        and not facts.shape_overrides
        and facts.has_sink
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and facts.window_left is None
        and not facts.right_band_widening
        and ((facts.causal and facts.bottom_right and 1 <= facts.s_q <= SM107_SINK_DECODE_MAX_S_Q) or (not facts.causal and facts.s_q == 1))
        and facts.h_kv > 0
        and facts.h_q % facts.h_kv == 0
        and facts.h_q // facts.h_kv in SM107_SINK_DECODE_GROUPS
        and facts.b * facts.h_kv >= SM107_SINK_DECODE_MIN_UNITS
        and SM107_SINK_DECODE_KV_TOKENS[0] <= facts.s_kv <= SM107_SINK_DECODE_KV_TOKENS[1]
    ):
        return LEAD
    # Paged dense-Q d256 decode on the Rubin decode tile -- FlashInfer's cuDNN decode graph shape -- LEADs inside its measured bands
    # (module docstring, "PAGED dense-Q d256 half decode": the tile 0.43-0.90 of the backend's default plan on every cell with >= 4
    # units and >= 2**16 KV tokens in flight, both regimes; "A further band": group 32 from 2**17 tokens in flight); everything
    # unmeasured trails.
    if _sm107_paged_d256_decode_tile_leads(caps, facts):
        return LEAD
    if _prefer_paged_d256_lpt(facts):
        return LEAD
    unsplit = hasattr(knobs, "split_kv") and knobs.split_kv in (None, 1)
    # A full first wave can still favor FROST even when splitting adds cost.
    # Share the qualified prefix envelope with candidate generation; skip split-only
    # LEAD checks when placing an explicitly unsplit candidate plan.
    if paged_d256_prefix_launch(caps, facts) is not None or (
        not unsplit and (nonpaged_thd_split_choice(caps, facts)[0] > 1 or paged_thd_split_choice(caps, facts)[0] > 1)
    ):
        return LEAD
    if _d128_one_decode_tile_wave(caps, facts):
        return LEAD
    if _d512_thd_prefill(facts):
        return LEAD
    if not (facts.thd or facts.has_paged_kv or facts.has_sink) and (facts.window_left is None or _d512_swa(facts)):
        # Dense, measured on a gr100 board (216 SMs) against cuDNN 9.27 (2026-10-08).
        flavor = _selected_d_shape(caps, facts)
        if 2 <= facts.s_q <= DECODE_SHAPED_MAX_S_Q:
            return LEAD  # d192-d512 0.04-0.75 of the backend; d64/d128 on the decode tile 0.02-0.93 (144 cases)
        elif facts.s_q == 1 and _sm107_d512_dense_q1(facts):
            return LEAD
        elif facts.s_q > DECODE_SHAPED_MAX_S_Q:
            if flavor == (512, 512):
                return LEAD  # d512 and its d320-d448 envelope: 0.08-0.67
            d128 = (
                (facts.d_qk, facts.d_v) == (128, 128)
                and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
                and facts.s_q >= SM107_D128_CHUNKED_MIN_S_Q
            )
            max_tiles = SM107_D128_CHUNKED_MAX_Q_TILES if d128 else CHUNKED_MAX_Q_TILES
            long_d256 = (
                (facts.d_qk, facts.d_v) == (256, 256)
                and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
                and facts.causal
                and facts.h_q != facts.h_kv
                and facts.s_q >= SM107_D256_LONG_CHUNK_MIN_S_Q
                and facts.s_kv >= SM107_D256_LONG_CHUNK_MIN_KV
            )
            long_d192 = (
                (facts.d_qk, facts.d_v) == (192, 128)
                and facts.dtype == cudnn.data_type.BFLOAT16
                and facts.causal
                and facts.s_q >= SM107_D192_LONG_CHUNK_MIN_S_Q
                and facts.s_kv >= SM107_D192_LONG_CHUNK_MIN_KV
            )
            if (
                d128
                and facts.causal
                and facts.h_q != facts.h_kv
                and facts.s_kv >= SM107_D128_WHOLE_PACK_MIN_KV
                and _q_tiles(facts) <= SM107_D128_WHOLE_PACK_MAX_Q_TILES
            ):
                from .heuristics import _pack_gqa_eligible, _pack_gqa_group

                if _pack_gqa_group(caps, facts, 128, _pack_gqa_eligible(caps, facts, 128)) == facts.h_q // facts.h_kv:
                    max_tiles = SM107_D128_WHOLE_PACK_MAX_Q_TILES
            if facts.s_q < facts.s_kv and facts.s_kv >= CHUNKED_MIN_KV_TOKENS and (long_d256 or long_d192 or _q_tiles(facts) <= max_tiles):
                return LEAD  # chunked, d64-d256: 0.04-1.00; squares and wider chunks stay mixed (up to 1.98x)
            if _sm107_dense_chunk(facts):
                return LEAD
    if _sm107_paged_gqa_prefill(facts):
        return LEAD
    return TRAIL


def _sm107_d512_dense_q1(facts) -> bool:
    """Study sm107_d512_dense_q1_20261225 (module docstring): one dense half query row packs the GQA group into the decode tile,
    at d512 for power-of-two groups (G12 lost 1.19-1.20x) and at MLA-absorbed D576 x 512 for any group; MHA, a K/V dtype other
    than Q's, the d320-d448 envelope and a top-left diagonal keep the backend."""
    group = facts.h_q // facts.h_kv if facts.h_kv and facts.h_q % facts.h_kv == 0 else 0
    return (
        (facts.d_qk, facts.d_v) in ((512, 512), (576, 512))
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and facts.kv_dtype == facts.dtype
        and group > 1
        and ((facts.d_qk, facts.d_v) == (576, 512) or not group & (group - 1))
        and facts.s_kv >= SM107_D512_DENSE_Q1_MIN_KV
        and facts.window_left is None
        and not facts.right_band_widening
        and (facts.bottom_right or not facts.causal)
    )


def _place_sm107_mxfp8(caps: Capabilities, facts) -> str:
    """LEAD on exact cc 10.7 for every graph the row admits; TRAIL on any other device.

    A ranking hold, not a per-shard timing fit (module docstring, "SM107 MXFP8 row").  Eligibility stays with
    ``engines.mismatch`` (dense BSHD, exact native head dims; THD / paged / split / PackGQA decline
    there) -- nothing is admitted here.  The row's arch range reaches cc 11.9 (``sm_hi``); any part other
    than the one it was qualified on trails, as the half row does.

    D64 trails the backend unless the graph asks for Amax_O: backend engine 18 runs the dense D64 prefill ahead of
    the D128 body's D64 flavor. The Amax_O clause stands in for the backend's Amax_O, which ``backend_guard`` does not
    cover yet (module docstring); its single-query planning is excluded by ``backend_guard``, not by this rule."""
    if facts.device_cc != (10, 7):
        return TRAIL
    if (facts.d_qk, facts.d_v) == (64, 64) and facts.amax_o_t is None:
        return TRAIL
    return LEAD


def _planned_split(row: str, facts, knobs=None) -> int:
    """The KV split the plan of ``row`` runs on ``facts`` (1 = unsplit): the proposed plan's ``knobs``, or without them
    the row's first knob set."""
    if knobs is not None:
        return knobs.split_kv or 1
    from .engines import sm100_legacy_policy_spec
    from .heuristics import _knob_sets

    sets = _knob_sets(sm100_legacy_policy_spec(row), facts)
    return (sets[0].split_kv or 1) if sets else 1


# The per-tensor FP8 decode bodies run the same pipeline for E4M3 O and half O (FlashInfer / vLLM pass BF16 O); only the
# epilogue store differs, so the decode classes below admit both.
_FP8_DECODE_OUT_DTYPES = (cudnn.data_type.FP8_E4M3, cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)


def _fp8_decode_dtypes(facts, half_o: bool = True) -> bool:
    """Per-tensor E4M3 Q/K/V with an O dtype the FP8 decode classes cover (E4M3 only when not ``half_o``)."""
    if facts.dtype != cudnn.data_type.FP8_E4M3:
        return False
    if facts.dtype_o == cudnn.data_type.FP8_E4M3:
        return True
    return half_o and facts.dtype_o in _FP8_DECODE_OUT_DTYPES and not facts.is_mxfp8


def _sm100_fp8_decode_leads(facts, knobs=None) -> bool:
    """SM100 per-tensor FP8 decode-shaped GQA graphs FROST leads (module docstring, "SM100 per-tensor FP8 row")."""
    shape = (facts.d_qk, facts.d_v)
    sink_d64 = shape == (64, 64) and facts.has_sink
    if facts.thd or facts.o_block_scale or facts.has_epilogue_gate or not facts.h_kv or facts.h_q <= facts.h_kv:
        return False
    if not _fp8_decode_dtypes(facts):
        return False
    if shape == (512, 512):
        # Measured: dense unpadded KV, or paged KV with per-request lengths; MTP rows under the bottom-right causal diagonal,
        # and the one mask-free paged row, which has no backend plan
        kv_measured = facts.padded == facts.has_paged_kv
        mtp = facts.s_q >= 2 and facts.causal and facts.bottom_right
        paged_row = facts.has_paged_kv and facts.s_q == 1 and not facts.causal
        floor = mtp and facts.b * facts.h_q < SM100_FP8_D512_MTP_FLOOR_HEADS and facts.s_kv < SM100_FP8_D512_MTP_FLOOR_KV
        masks_measured = not facts.right_band_widening and facts.window_left is None and not facts.has_sink
        return kv_measured and (mtp or paged_row) and masks_measured and not floor
    if facts.s_kv < SM100_FP8_DECODE_MIN_KV:
        return False  # measured from a 1k cache
    if facts.right_band_widening:
        return False  # measured causal (diagonal right bound 0) or mask-free
    if (facts.window_left is not None and not sink_d64) or (facts.has_sink and not sink_d64):
        return False
    if sink_d64:
        if facts.window_left is None and _planned_split("sdpa_fwd_prefill_sm100_fp8", facts, knobs) >= 2:
            return True  # the whole cache splits (heuristics._split_points), at any batch (sm100_fp8_sink_place_v2_20261126)
        # windowed: one query row at any batch; any S_q on cc 10.0 / 10.3 (study deca_fp8_d64_sink_swa_20261207). Full cache: a
        # few KV units lose unsplit
        windowed = facts.window_left is not None and (facts.s_q == 1 or facts.device_cc in ((10, 0), (10, 3)))
        return facts.b * facts.h_kv >= SM100_FP8_SINK_DECODE_MIN_KV_UNITS or windowed
    return facts.s_q >= 2 and shape in ((128, 128), (256, 256))


def _sm100_fp8_decode_gap(caps: Capabilities, facts) -> Optional[str]:
    """Studies sm100_fp8_decode_gaps_20261118 and sm100_fp8_decode_v3_20261122 (module docstring, "SM100 per-tensor FP8 row"): LEAD
    for the decode classes they shipped, None for every other graph (the hand rules below decide those, as before). The kernels pack
    the GQA group only when it is a power of two; the row's own packing decides the regime, as ``placement_table._decode_pack_group``
    does without its S_q <= 4 depth."""
    if facts.device_cc not in ((10, 0), (10, 3)) or facts.thd or facts.o_block_scale or facts.has_epilogue_gate or not facts.h_kv:
        return None
    if not _fp8_decode_dtypes(facts):
        return None
    group = facts.h_q // facts.h_kv
    if not 1 < group <= SM100_FP8_GAP_MAX_GROUP or facts.s_q > DECODE_SHAPED_MAX_S_Q or facts.s_kv < SM100_FP8_DECODE_MIN_KV:
        return None
    if facts.right_band_widening or facts.padded != facts.has_paged_kv or (facts.has_paged_kv and facts.page_size != SM100_FP8_GAP_PAGE):
        return None
    if (facts.s_q > 1 and not (facts.causal and facts.bottom_right)) or (facts.causal and not facts.bottom_right):
        return None  # measured under the bottom-right diagonal (the window's anchor at s_q == 1)
    from .heuristics import _pack_gqa_eligible, _pack_gqa_group

    packed = _pack_gqa_group(caps, facts, 128, _pack_gqa_eligible(caps, facts, 128)) == group
    window = facts.window_left is not None
    keys = min(facts.s_kv, facts.window_left + 1 + facts.s_q) if window else facts.s_kv
    shape = (facts.d_qk, facts.d_v)
    if shape == (64, 64) and facts.has_paged_kv and not facts.has_sink:
        lead = packed or (window and facts.s_q > 1 and facts.s_kv <= SM100_FP8_D64_WIN_UNPACKED_MAX_KV)
    elif facts.s_q == 1:
        return None
    elif shape == (128, 128) and facts.has_paged_kv and window and not facts.has_sink:
        # unpacked: cc 10.0 keeps its S_q bound; cc 10.3 was fit on B300 against GB300, whose few-unit rows lose
        tokens = facts.b * facts.h_kv * keys
        if packed:
            lead = tokens >= SM100_FP8_D128_WIN_PACKED_MIN_TOKENS
        elif facts.device_cc == (10, 0):
            lead = facts.s_q <= SM100_FP8_D128_WIN_UNPACKED_MAX_S_Q
        else:
            lead = facts.b * facts.h_kv >= SM103_FP8_D128_WIN_UNPACKED_MIN_UNITS
    elif shape == (192, 128) and not window and not facts.has_sink:
        lead = packed  # dense or paged; unpacked failed its holdout in both
    elif shape == (192, 128) and not facts.has_paged_kv and window and facts.has_sink:
        tokens = facts.b * facts.h_kv * keys
        lead = tokens >= SM100_FP8_D192_SINK_PACKED_MIN_TOKENS if packed else facts.device_cc == (10, 0) and tokens >= SM100_FP8_D192_SINK_UNPACKED_MIN_TOKENS
    elif shape == (192, 128) and window and facts.has_sink:  # paged; the unpacked bound failed the B300 holdout
        tokens = facts.b * facts.h_kv * keys
        units_lead = facts.b * facts.h_kv >= SM100_FP8_D192_PAGED_SINK_PACKED_MIN_UNITS
        lead = units_lead if packed else facts.device_cc == (10, 0) and tokens >= SM100_FP8_D192_PAGED_SINK_UNPACKED_MIN_TOKENS
    elif shape == (256, 256) and facts.has_paged_kv and window and not facts.has_sink:
        lead = packed
    else:
        return None
    return LEAD if lead else None


def _sm100_fp8_paged_d128_decode_leads(caps: Capabilities, facts, knobs=None) -> bool:
    """Study sm100_fp8_paged_d128_decode_20261205 (module docstring, "SM100 per-tensor FP8 row"): whether FROST leads cc 10.0 / 10.3
    paged d128 decode at s_q == 1 with E4M3 Q/K/V and an E4M3, BF16 or FP16 O, inside the class box of ``SM100_FP8_PAGED_D128_Q1``.
    s_q >= 2 leads in ``_sm100_fp8_decode_leads``. Every measured group packed whole; an unpacked graph keeps the backend."""
    if facts.device_cc not in ((10, 0), (10, 3)) or (facts.d_qk, facts.d_v) != (128, 128) or not facts.h_kv or facts.s_q != 1:
        return False
    if not (facts.has_paged_kv and facts.padded) or (facts.causal and not facts.bottom_right) or facts.thd or facts.right_band_widening:
        return False
    if facts.o_block_scale or facts.has_epilogue_gate:
        return False
    if not _fp8_decode_dtypes(facts) or facts.is_mxfp8:
        return False
    if facts.has_sink:
        return False
    if facts.has_bias or facts.has_dropout or facts.page_size not in SM100_FP8_PAGED_D128_PAGES or facts.s_kv < SM100_FP8_DECODE_MIN_KV:
        return False
    group = facts.h_q // facts.h_kv
    if facts.window_left is not None and group > 8:
        return False  # a window rides the swap-AB route only up to eight rows
    if not 1 < group <= SM100_FP8_GAP_MAX_GROUP:
        return False
    from .heuristics import _pack_gqa_eligible, _pack_gqa_group

    if _pack_gqa_group(caps, facts, 128, _pack_gqa_eligible(caps, facts, 128)) != group:
        return False
    o = "FP8_E4M3" if facts.dtype_o == cudnn.data_type.FP8_E4M3 else "BFLOAT16"
    max_units = SM100_FP8_PAGED_D128_Q1[(facts.device_cc, o)]
    return max_units is None or facts.b * facts.h_kv <= max_units


def _sm100_quant_window_square_leads(caps: Capabilities, facts, mxfp8: bool) -> bool:
    """Studies sm100_quant_window_square_20261130 and sm103_quant_window_transfer_20261130 (module docstring, "SM100 quantized
    windowed squares"): whether FROST leads a cc 10.0 / 10.3 dense causal square with a left window, per-tensor FP8 (E4M3 in and out)
    or MXFP8 (BF16 O), at d64 / d128. The class is the row's own GQA packing: MHA, the whole group packed, or unpacked. Classes without
    a shipped rule, and graphs outside the measured box, return False and keep the backend."""
    cc = tuple(facts.device_cc or ())
    if cc not in ((10, 0), (10, 3)) or facts.thd or facts.has_paged_kv or facts.padded or facts.window_left is None or not facts.causal:
        return False
    if facts.has_sink or facts.right_band_widening or facts.o_block_scale or facts.has_epilogue_gate or facts.has_bias or facts.has_dropout:
        return False
    if getattr(facts, "has_score_mod", False) or getattr(facts, "has_alibi", False) or getattr(facts, "has_block_mask", False):
        return False
    out = cudnn.data_type.BFLOAT16 if mxfp8 else cudnn.data_type.FP8_E4M3
    if facts.dtype != cudnn.data_type.FP8_E4M3 or facts.dtype_o != out or bool(facts.is_mxfp8) != mxfp8:
        return False
    keys = facts.window_left + 1
    if facts.d_qk != facts.d_v or facts.d_qk not in (64, 128) or facts.s_q != facts.s_kv or facts.s_q < max(SM100_QUANT_WINDOW_MIN_S, 2 * keys):
        return False
    if not SM100_QUANT_WINDOW_KEYS[0] <= keys <= SM100_QUANT_WINDOW_KEYS[1]:
        return False
    if not facts.h_kv or facts.h_q % facts.h_kv or facts.h_q > SM100_QUANT_WINDOW_MAX_HEADS:
        return False
    from cudnn.sdpa.placement_table import log2_kv, log2_tiles, log2_work
    from .heuristics import _pack_gqa_eligible, _pack_gqa_group

    group = facts.h_q // facts.h_kv
    packed = group > 1 and _pack_gqa_group(caps, facts, 128, _pack_gqa_eligible(caps, facts, 128)) == group
    if facts.d_qk == 64:
        if group == 1:
            if mxfp8:
                return log2_work(facts) >= SM100_MXFP8_WINDOW_D64_MHA_MIN_COST
            return cc == (10, 0) and log2_kv(facts) <= SM100_FP8_WINDOW_D64_MHA_MAX_KV  # cc 10.3 failed the GB300 nightly
        if mxfp8:
            return not packed  # the MXFP8 d64 row packs no group; a packed class was never measured
        return packed or log2_tiles(facts) <= SM100_FP8_WINDOW_D64_UNPACKED_MAX_TILES
    if not packed:
        return False  # d128 MHA and unpacked GQA failed their holdouts
    return log2_tiles(facts) >= SM100_MXFP8_WINDOW_D128_PACKED_MIN_TILES if mxfp8 else log2_work(facts) >= SM100_FP8_WINDOW_D128_PACKED_MIN_COST


def _place_sm100_fp8(caps: Capabilities, facts, knobs=None) -> str:
    # Measured: dense per-tensor E4M3, O E4M3 + Amax_O, no sink / block-scaled O, a window only inside _d512_swa and the
    # windowed squares of _sm100_quant_window_square_leads; decode-shaped GQA (s_q <= 16) also paged and with a d64 sink.
    gap = _sm100_fp8_decode_gap(caps, facts)
    if gap is not None:
        return gap
    if _sm100_fp8_paged_d128_decode_leads(caps, facts, knobs):
        return LEAD
    if facts.s_q <= DECODE_SHAPED_MAX_S_Q and _sm100_fp8_decode_leads(facts, knobs):
        return LEAD
    if _sm100_quant_window_square_leads(caps, facts, mxfp8=False):
        return LEAD
    if facts.thd or facts.has_paged_kv or (facts.window_left is not None and not _d512_swa(facts)) or facts.has_sink or facts.o_block_scale:
        return TRAIL
    flavor = _selected_d_shape(caps, facts)
    if facts.s_q == 1:
        return TRAIL if flavor in ((64, 64), (128, 128)) else LEAD  # d128 loses 1.3-2.7x; d192+ has no backend engine
    if facts.s_q <= DECODE_SHAPED_MAX_S_Q:
        return TRAIL  # not measured for FP8
    tiles = _q_tiles(facts)
    if _synth_kv_padding(caps, facts) and tiles * facts.s_kv < FP8_SYNTH_KV_MIN_TILE_KV:
        return TRAIL
    if flavor == (512, 512) and facts.h_q >= FP8_D512_WIDE_Q_HEADS:
        return LEAD
    if facts.s_kv < FP8_MIN_KV_TOKENS and tiles <= (facts.device_sm_count or 148):
        return TRAIL
    if flavor in ((256, 256), (512, 512)):
        return LEAD  # past the launch-bound region: d256 0.09-0.69, d512 0.20-0.76
    if facts.s_q >= facts.s_kv:
        return TRAIL  # d128 squares parity (0.85-1.05), d192 0.84-1.01
    if flavor == (192, 128):
        # cc 10.3: the long-chunk study covers bottom-right causal MHA with E4M3 Q/K/V/O.
        # Keep the existing tile policy for other alignments, grouped heads and dtypes.
        # The long-chunk override is qualified from this KV length. Keep the existing tile policy on shorter caches.
        # Per-tensor FP8 classes are excluded from the generated placement table, so this remains in the FP8 policy.
        long_chunk = (
            facts.device_cc == (10, 3)
            and facts.causal
            and facts.bottom_right
            and facts.h_q == facts.h_kv
            and facts.dtype == cudnn.data_type.FP8_E4M3
            and facts.dtype_o == cudnn.data_type.FP8_E4M3
            and facts.s_q >= SM103_FP8_D192_LONG_CHUNK_MIN_S_Q
            and facts.s_kv >= SM103_FP8_D192_LONG_CHUNK_MIN_S_KV
        )
        return LEAD if tiles <= FP8_D192_MAX_Q_TILES or long_chunk else TRAIL
    return LEAD if tiles <= CHUNKED_MAX_Q_TILES or facts.s_q <= FP8_D128_ANY_TILES_MAX_S_Q else TRAIL


def _fp8_paged_decode(facts, sink: bool = False, half_o: bool = False) -> bool:
    """A per-tensor E4M3 decode / MTP graph over E4M3 page pools with a dense (padded) Q and E4M3 O (or half O when ``half_o``):
    one row (mask-free, or a bottom-right window) or s_q 2-16 under the bottom-right diagonal, with a sink only when ``sink``.
    The FP8 rows' paged measurements cover these."""
    rows = 1 <= facts.s_q <= DECODE_SHAPED_MAX_S_Q and (facts.bottom_right if facts.causal else facts.s_q == 1)
    return (
        facts.has_paged_kv
        and facts.padded
        and not facts.thd
        and rows
        and bool(facts.h_kv)
        and facts.h_q % facts.h_kv == 0
        and not (facts.right_band_widening or (facts.has_sink and not sink) or facts.o_block_scale or facts.has_epilogue_gate)
        and _fp8_decode_dtypes(facts, half_o)
    )


def _sm107_fp8_paged_decode_leads(caps: Capabilities, facts) -> bool:
    """cc 10.7 per-tensor FP8 paged decode / MTP (module docstring, "SM107 per-tensor FP8 row"): d256 leads; d64 / d128 lead
    where the row packs a GQA group whole, d128 at s_q == 1 for groups up to SM107_FP8_PAGED_D128_MAX_GROUP, with or without a sink;
    d512 leads for GQA without a window."""
    if facts.device_cc != (10, 7) or not _fp8_paged_decode(facts, sink=True, half_o=True):
        return False
    heads, group = (facts.d_qk, facts.d_v), facts.h_q // facts.h_kv
    if facts.has_sink and heads not in ((64, 64), (128, 128)):
        return False
    if heads == (512, 512):
        return group > 1 and facts.window_left is None
    if heads == (256, 256):
        return True
    if heads not in ((64, 64), (128, 128)) or group == 1:
        return False
    if heads == (128, 128) and facts.s_q == 1 and group > SM107_FP8_PAGED_D128_MAX_GROUP:
        return False
    from .heuristics import _pack_gqa_eligible, _pack_gqa_group

    return _pack_gqa_group(caps, facts, 128, _pack_gqa_eligible(caps, facts, 128)) == group


def _sm107_fp8_d192_decode_gap(caps: Capabilities, facts) -> Optional[str]:
    """Study sm107_fp8_d192_decode_20261118 (module docstring, "SM107 per-tensor FP8 row"): LEAD for the cc 10.7 dense d192 x 128
    verify / MTP graphs (S_q 2-16) whose GQA group the row packs whole, with the full cache or with a window and a sink past a
    tokens floor, and for the full-cache graphs over E4M3 page pools (``_fp8_paged_decode``, E4M3 O; study
    sm107_fp8_d192_paged_mtp_20261225); None for every other graph (the rules below decide those, as before). The unpacked classes did not ship (one
    vacuous holdout, one with no feasible rule); at S_q 1 the backend builds no plan, so FROST runs either way."""
    if facts.device_cc != (10, 7) or facts.thd or facts.o_block_scale or facts.has_epilogue_gate:
        return None
    paged = facts.has_paged_kv or facts.padded
    if paged and not (facts.has_paged_kv and _fp8_paged_decode(facts, sink=True, half_o=False)):
        return None
    if (facts.d_qk, facts.d_v) != (192, 128) or facts.dtype != cudnn.data_type.FP8_E4M3 or facts.dtype_o != cudnn.data_type.FP8_E4M3:
        return None
    if not facts.h_kv or facts.h_q % facts.h_kv or facts.right_band_widening:
        return None
    group = facts.h_q // facts.h_kv
    if not 1 < group <= SM107_FP8_D192_GAP_MAX_GROUP or not 1 < facts.s_q <= DECODE_SHAPED_MAX_S_Q or facts.s_kv < SM107_FP8_D192_MIN_KV:
        return None
    if not (facts.causal and facts.bottom_right):
        return None
    from .heuristics import _pack_gqa_eligible, _pack_gqa_group

    if _pack_gqa_group(caps, facts, 128, _pack_gqa_eligible(caps, facts, 128)) != group:
        return None
    window = facts.window_left is not None
    if paged and (window or facts.has_sink):
        return None  # the dense tokens floor did not transfer: window + sink lost up to 1.36x at 16k-33k tokens
    if paged and (facts.s_kv < SM107_FP8_D192_PAGED_MIN_KV or group & (group - 1)):
        return None
    if not window and not facts.has_sink:
        return LEAD  # holdout 0.102 (worst 0.284); vr200 run-561 mimo full rows 0.03-0.14
    if window and facts.has_sink:
        keys = min(facts.s_kv, facts.window_left + 1 + facts.s_q)
        return LEAD if facts.b * facts.h_kv * keys >= SM107_FP8_D192_SINK_MIN_TOKENS else None  # holdout 0.332 (worst 0.698)
    return None


def _place_sm107_fp8(caps: Capabilities, facts, knobs=None) -> str:
    # Measured: exact cc 10.7, dense per-tensor E4M3, causal (TL / BR) or mask-free, Stats on or off; and paged D512 decode.
    gap = _sm107_fp8_d192_decode_gap(caps, facts)
    if gap is not None:
        return gap
    if _sm107_fp8_paged_decode_leads(caps, facts):
        return LEAD
    if _sm107_fp8_d64_sink_decode_leads(facts, knobs):
        return LEAD
    if (
        facts.device_cc != (10, 7)
        or facts.thd
        or facts.has_paged_kv
        or facts.padded
        or (facts.window_left is not None and not _d512_swa(facts))
        or facts.right_band_widening
        or facts.has_sink
        or facts.o_block_scale
        or facts.has_epilogue_gate
        or facts.dtype != cudnn.data_type.FP8_E4M3
    ):
        return TRAIL
    if (facts.d_qk, facts.d_v) == (128, 128):
        return LEAD if _sm107_fp8_d128_chunk_leads(caps, facts) else TRAIL
    if (facts.d_qk, facts.d_v) not in ((256, 256), (512, 512)):
        return TRAIL  # d192 0.88-1.14 with tails to 1.88; FROST loses 1.25-1.82x at b * h_q >= 128
    if facts.s_kv <= SM107_FP8_TINY_MAX_KV and _q_tiles(facts) <= SM107_FP8_TINY_MAX_Q_TILES:
        return TRAIL  # one KV tile, <= 8 Q tiles: both ~7 us; d512 b1 8/1 q32 kv128 loses 1.07-1.12 (graph and eager)
    return LEAD  # d256 0.16-0.96, d512 0.13-0.81 (module docstring); the backend does not build s_q == 1 here (NVRTC)


def _sm107_fp8_d64_sink_decode_leads(facts, knobs=None) -> bool:
    """cc 10.7 per-tensor FP8 dense d64 decode / MTP with a sink, no window or a short one (module docstring, "SM107 per-tensor FP8 row")."""
    if (
        facts.device_cc != (10, 7)
        or facts.dtype != cudnn.data_type.FP8_E4M3
        or (facts.d_qk, facts.d_v) != (64, 64)
        or not facts.has_sink
        or (facts.window_left is not None and facts.window_left > SM107_FP8_D64_SINK_MAX_WINDOW)
        or facts.thd
        or facts.has_paged_kv
        or facts.padded
        or facts.right_band_widening
        or facts.o_block_scale
        or facts.has_epilogue_gate
        or not 1 <= facts.s_q <= 4
        or (facts.s_q > 1 and not (facts.causal and facts.bottom_right))
    ):
        return False
    if facts.window_left is not None:
        group = facts.h_q // facts.h_kv if facts.h_kv and facts.h_q % facts.h_kv == 0 else 0
        return group > 0 and not group & (group - 1) and facts.b * facts.h_kv >= SM107_FP8_D64_SINK_DECODE_MIN_UNITS
    if facts.s_q > 1 or facts.b * facts.h_kv >= SM107_FP8_D64_SINK_DECODE_MIN_UNITS:
        return True
    return _planned_split("sdpa_fwd_prefill_sm107_fp8", facts, knobs) >= 2  # the whole cache splits (sm107_fp8_sink_place_20261126)


def _sm107_fp8_d128_chunk_leads(caps: Capabilities, facts) -> bool:
    """cc 10.7 per-tensor FP8 d128 chunks (module docstring, "SM107 per-tensor FP8 row")."""
    if not 1 < facts.s_q < facts.s_kv or not facts.h_kv or facts.h_q % facts.h_kv:
        return False  # squares lose 1.04-1.58x
    group = facts.h_q // facts.h_kv
    if group & (group - 1):
        return False  # group does not divide the Q tile: unpacked, b > 1 loses 1.3-1.75x
    if group == 1 and (not facts.causal or facts.b * facts.h_q > (facts.device_sm_count or 0) // 2 or facts.s_q > SM107_FP8_D128_MHA_MAX_S_Q):
        # MHA past one wave of 2-SM clusters: 128 units 1.24-1.77x, 96 units 0.90-0.97; mask-free 64-96 units 1.20-1.22
        return False
    if not facts.causal:
        # off the KV tile the mask-free graph cannot split (2-5x slower)
        return facts.s_q <= SM107_FP8_D128_MASKFREE_MAX_S_Q and not _synth_kv_padding(caps, facts)
    return (
        facts.bottom_right
        and facts.s_q <= SM107_FP8_D128_CAUSAL_MAX_S_Q
        and (facts.s_kv >= SM107_FP8_D128_LONG_KV or (facts.s_kv >= SM107_FP8_D128_MIN_KV and facts.s_kv >= SM107_FP8_D128_KV_PER_Q * facts.s_q))
    )


def _sm120_fp8_sink_leads(facts) -> bool:
    """A dense per-tensor E4M3 graph with a sink inside the measured classes (module docstring, "SM120 per-tensor FP8 row ...
    with a sink"): exact d64 at any s_q, window or not, except a left window of at most SM120_FP8_SINK_SHORT_WINDOW keys past
    the MTP rows; and exact d128 decode-shaped (s_q <= 16) without a window; under the masks measured there (bottom-right
    causal, or none at s_q == 1). d128 prefill and windowed d128 decode keep the backend. A hand rule because
    placement_table's class key excludes FP8 graphs (Rule S12)."""
    # Measured masks only: bottom-right causal, or no mask at all at s_q == 1. A top-left causal single query over a longer
    # cache sees only the first key, a different class the study did not time.
    unmasked_q1 = facts.s_q == 1 and not facts.causal and facts.window_left is None
    if not (unmasked_q1 or (facts.causal and facts.bottom_right)):
        return False
    if (facts.d_qk, facts.d_v) == (64, 64):
        short_window = facts.window_left is not None and facts.window_left < SM120_FP8_SINK_SHORT_WINDOW
        return not (short_window and facts.s_q > SM120_FP8_SINK_SHORT_WINDOW_MAX_S_Q)
    return (facts.d_qk, facts.d_v) == (128, 128) and facts.s_q <= DECODE_SHAPED_MAX_S_Q and facts.window_left is None


def _sm120_fp8_paged_thd(facts) -> bool:
    """A THD per-tensor E4M3 query (E4M3 O, longest query at least 16 rows, longest cache at least 1024 keys) over E4M3 pools of
    16 / 32 / 64-token pages under the bottom-right diagonal,
    equal head dims 64 / 128 / 256, no window, sink, right band, block-scaled O or gate: the module docstring's paged THD ledger."""
    return (
        facts.thd
        and facts.has_paged_kv
        and facts.s_q >= SM120_FP8_PAGED_THD_MIN_S_Q
        and facts.s_kv >= SM120_FP8_PAGED_THD_MIN_KV
        and facts.page_size in SM120_FP8_PAGED_THD_PAGES
        and facts.causal
        and facts.bottom_right
        and facts.d_qk == facts.d_v
        and facts.d_qk in SM120_FP8_PAGED_THD_HEAD_DIMS
        and facts.window_left is None
        and bool(facts.h_kv)
        and facts.h_q % facts.h_kv == 0
        and not (facts.right_band_widening or facts.has_sink or facts.o_block_scale or facts.has_epilogue_gate)
        and _fp8_decode_dtypes(facts, half_o=False)
    )


def _place_sm120_fp8(facts) -> str:
    # Measured: cc 12.0, dense per-tensor E4M3, causal (TL / BR), mask-free or a left window; and paged decode / MTP.
    if _fp8_paged_decode(facts) or _sm120_fp8_paged_thd(facts):
        return LEAD
    if facts.has_sink and (facts.d_qk, facts.d_v) == SM120_FP8_PAGED_SINK_HEADS and _fp8_paged_decode(facts, sink=True):
        return LEAD  # d64 paged decode / MTP with a sink, window or not (module docstring)
    if facts.thd or facts.padded or facts.right_band_widening or facts.o_block_scale or facts.has_epilogue_gate or facts.dtype != cudnn.data_type.FP8_E4M3:
        return TRAIL
    if facts.has_sink:
        return LEAD if _sm120_fp8_sink_leads(facts) else TRAIL
    short_kv = facts.s_kv <= SM120_FP8_SHORT_KV or (not facts.causal and facts.s_kv <= SM120_FP8_MASKFREE_SHORT_KV)
    if 64 < max(facts.d_qk, facts.d_v) <= 128 and facts.s_q > DECODE_SHAPED_MAX_S_Q and short_kv:
        return TRAIL  # d128 prefill on a short cache: 0.81-1.19 (module docstring)
    return LEAD  # d64 0.47-0.84, d128 0.67-1.03, decode-shaped 0.28-0.34; the backend plans no s_q == 1 or d > 128 graph


SM90_D128_HAND_RULE_CLASSES = frozenset(
    {
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "gqa_unpacked", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "gqa_unpacked", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "none", False, "mha", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "none", False, "mha", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "gqa", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "gqa", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_tl", False, "mha", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_tl", False, "mha", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "mha", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "mha", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "verify", "dense", "causal_br", False, "gqa", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "verify", "dense", "causal_br", False, "gqa", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "verify", "dense", "none", False, "gqa", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "verify", "dense", "none", False, "gqa", False),
    }
)
"""The exact dense d128 classes study ``sm90_d128_h100_refit_20261114`` fitted without a qualifying entry: its fresh
holdout failed the generated entry there, or its on/off-tile twin's (keyed bf16; an f16 graph of the class reads the
same rule, as the study's f16 transfer check qualified the bf16 entries for f16). :func:`_place_sm90_d128` answers
exactly these (Rule S12)."""


def _place_sm90_d128(facts) -> str:
    """An exact dense d128 graph on the SM90 row: #378's D128 template (the 128 x 128 tile) leads where it serves the
    graph, except MHA with short or memory-bound work (module docstring); a graph it does not serve runs the
    64 x 64 tile, which trails the backend. On study ``sm90_d128_h100_refit_20261114``'s fresh holdout the rule
    (the default placement there) beat the generated single-threshold entries of the classes
    ``SM90_D128_HAND_RULE_CLASSES`` names, worst case per class: prefill by 4 to 18%, mtp by 6 to 11%, verify by
    2.1 to 3.6x; and the table's features (cost, tiles, rows, kv, q) do not carry what it reads (the mean KV
    tiles per Q tile of a causal plan, MHA S_q 128)."""
    from cudnn.sdpa.fwd.config_sm90 import d128_causal_kv_tiles, d128_graph_decline

    if d128_graph_decline(facts) is not None:
        return TRAIL
    if facts.h_q == facts.h_kv:
        if facts.s_q <= SM90_D128_MHA_TRAIL_MAX_SQ:
            return TRAIL
        if facts.causal:
            kv_tiles = d128_causal_kv_tiles((facts.b, facts.h_q, facts.h_kv, facts.s_q, facts.s_kv), bool(facts.bottom_right))
            if sum(kv_tiles) <= SM90_D128_MHA_TRAIL_MAX_L * len(kv_tiles):
                return TRAIL
    return LEAD


def _sm90_bias_lead(facts) -> bool:
    """A dense exact d128 / d256 graph with an additive bias in the Q/K/V dtype, unmasked or causal on a square, from
    ``SM90_BIAS_MIN_S_Q`` query rows (module docstring, study ``sm90_bias_fwd_20261123``). FROST runs it on the D128
    template (engine 20541) from config_sm90.D128_LEAD_MIN_SQ query rows, else on the three-WG body (engine 20540)."""
    from cudnn.sdpa import placement_table

    return bool(
        facts.has_bias
        and facts.bias_dtype == facts.dtype
        and (facts.d_qk, facts.d_v) in ((128, 128), (256, 256))
        and not placement_table._unmeasured(facts, "sdpa_fwd_prefill_sm90", bias_measured=True)
        and not (facts.thd or facts.has_paged_kv or facts.padded or facts.has_kv_mask or facts.has_sink or facts.window_left is not None)
        and not (facts.causal and facts.s_q != facts.s_kv)
        and facts.s_q >= SM90_BIAS_MIN_S_Q
        and facts.h_kv
        and facts.h_q % facts.h_kv == 0
    )


def _sm90_paged_thd_decode(caps: Capabilities, facts) -> Optional[str]:
    """SM90 THD-Q paged decode / MTP in the split domain, ahead of the table: its paged classes were measured on padded Q, where the
    backend's decode plan is fast; on THD Q the backend reads the cache unsplit (study sm90_paged_thd_decode_20261201). Single-row
    graphs of an unpackable group, and past one wave of unsplit CTAs single-row and unpacked graphs, trail. ``None`` outside the domain."""
    from .heuristics import SM90_PAGED_THD_DECODE_MAX_S_Q, _split_launch, _sm90_paged_thd_packed, _sm90_paged_thd_split

    if not (_sm90_paged_thd_split(caps, facts) and facts.s_q <= SM90_PAGED_THD_DECODE_MAX_S_Q):
        return None
    group = facts.h_q // facts.h_kv
    packed = _sm90_paged_thd_packed(caps, facts)
    if facts.s_q == 1 and group > 1 and not packed:
        # Unpacked GQA re-reads each KV head once per query head.
        return TRAIL
    launch = _split_launch(caps, facts, 64, 64, 1, group if packed else 1)
    if (facts.s_q == 1 or not packed) and launch.q_tiles * launch.heads_q * facts.b > (facts.device_sm_count or 0):
        return TRAIL
    return LEAD


def _sm90_backend_tile_use(facts) -> float:
    """The share of the backend's launched capacity that does useful work on a query-tiled grid: query rows over 128-row tiles, one
    CTA per (sequence, head, tile), over the full waves of SMs those CTAs occupy. Padded tiles and a part-empty last wave lower it."""
    sms = facts.device_sm_count or 0
    if sms <= 0:
        return 1.0
    rows = facts.b * facts.h_q * facts.s_q
    ctas = facts.b * facts.h_q * -(-facts.s_q // 128)
    return rows / 128 / (sms * -(-ctas // sms))


def _sm90_thd_override_leads(facts) -> bool:
    if facts.backend_lead_engine in SM90_THD_OVERRIDE_DECL_B_SLOW_ENGINES:
        return (
            facts.b >= SM90_THD_OVERRIDE_LEAD_MIN_DECL_B
            or facts.s_kv >= SM90_THD_OVERRIDE_LEAD_MIN_DECL_KV
            or (facts.s_q <= SM90_THD_OVERRIDE_CHUNK_MAX_DECL_S_Q and facts.s_kv >= SM90_THD_OVERRIDE_LEAD_MIN_DECL_KV_PER_Q * facts.s_q)
        )
    if facts.backend_lead_engine == 8:
        lo, hi = SM90_THD_OVERRIDE_ENG8_BACKENDS
        return lo <= cudnn.backend_version() < hi
    return False


def _place_sm90_f16(caps: Capabilities, facts) -> str:
    if _sm90_bias_lead(facts):
        return LEAD
    if facts.thd and facts.shape_overrides and not facts.has_paged_kv and _sm90_thd_override_leads(facts):
        return LEAD
    if not facts.thd and facts.shape_overrides and not facts.has_paged_kv:
        # The owner launches on the live extents, the backend's engines on the declared one (module docstring).
        return LEAD
    from .backend_guard import sm90_ragged_score_guarded

    if sm90_ragged_score_guarded(facts):
        # The backend's only plan left is the SM80 fallback; its SM90 plan returns once the guard records a fixed build.
        return LEAD
    if (facts.d_qk, facts.d_v) == (128, 128):
        from cudnn.sdpa import placement_table

        key = placement_table.class_key("sdpa_fwd_prefill_sm90", facts)
        if key is not None and key[:2] + ("bf16",) + key[3:] in SM90_D128_HAND_RULE_CLASSES:
            return _place_sm90_d128(facts)
    from .heuristics import _split_launch, _sm90_paged_thd_split

    if _sm90_paged_thd_split(caps, facts):
        # Packed and split by the SM90 model (study sm90_paged_thd_split_20261130). Past 64 query rows D64 (on the D128 storage tile)
        # trails at every split; D128 leads up to 128 query rows while its packed 64-row tiles fill less than one wave. D256 trails a
        # backend engine that runs these graphs fast (SM90_PAGED_THD_D256_FAST_BACKEND_ENGINES) once that engine's 128-row tiles do
        # enough useful work over the waves it launches; behind any other engine the packed body leads (study
        # sm90_paged_thd_retime_20261207).
        if facts.d_qk == 256:
            if (
                facts.backend_lead_engine in SM90_PAGED_THD_D256_FAST_BACKEND_ENGINES
                and _sm90_backend_tile_use(facts) >= SM90_PAGED_THD_D256_MAX_BACKEND_TILE_USE
            ):
                return TRAIL
        elif facts.s_q > 64:
            launch = _split_launch(caps, facts, 64, 64, 1, facts.h_q // facts.h_kv)
            under_one_wave = launch.q_tiles * launch.heads_q * facts.b < (facts.device_sm_count or 0)
            if facts.d_qk == 64 or facts.s_q > 128 or not under_one_wave:
                return TRAIL
        return LEAD
    if (facts.d_qk, facts.d_v) == (576, 512) and sm90_wide_head_mismatch(facts) is None:
        # MLA decode on engine 20540 (studies sm90_mla_decode_20261201, sm90_mla_heads_20261201).
        return LEAD
    # Measured only dense, exact d512 without a sink (a window only inside _d512_swa); everything else, paged KV included
    # (unmeasured since the row admits it), stays backend-first.
    if facts.thd or facts.has_paged_kv or (facts.window_left is not None and not _d512_swa(facts)) or facts.has_sink or (facts.d_qk, facts.d_v) != (512, 512):
        return TRAIL
    if facts.s_q == 1 and facts.b * facts.h_q < SM90_SQ1_MIN_Q_ROWS:
        return TRAIL
    return LEAD


def _place_sm120_f16(caps: Capabilities, facts) -> str:
    from cudnn.sdpa import placement_table
    from .heuristics import _SM120_GENERAL_HEAD_TILE_MAX, _sm120_decode_tile_m

    key = placement_table.class_key("sdpa_fwd_prefill_sm120", facts)
    if key is not None and key[:-1] == _SM120_PAGED_MTP_D128_CLASS and not facts.thd:
        # The group decides (the class key cannot carry it). Decode-tile graphs only: past 32 packed rows the prefill body runs and
        # the `gqa_body` entries answer (sm120_paged_d128_body_20261117). Holdouts: groups 5-16, 49 changed at 0.42-0.44, worst 1.06;
        # groups 4-5, 32 at 0.78-0.82, worst 1.03.
        group = facts.h_q // facts.h_kv
        lead = group >= SM120_PAGED_MTP_D128_MIN_GROUP or placement_table.log2_tiles(facts) <= SM120_PAGED_MTP_D128_MAX_LOG2_TILES
        return LEAD if lead else TRAIL
    if key is not None and key[:-1] == _SM120_PAGED_WINDOW_SQ1_D192_CLASS and placement_table.log2_tiles(facts) <= SM120_PAGED_WINDOW_SQ1_D192_MAX_LOG2_TILES:
        # ... and above it the rules below decide: a table entry would also trail the power-of-two groups they lead, and no
        # single-feature entry was feasible. Holdout: 52 changed at 0.34-0.37, worst 0.78 (sm120_paged_window_decode_d192x192_v2_20261117).
        return LEAD
    narrow_paged = facts.has_paged_kv and max(facts.d_qk, facts.d_v) <= _SM120_GENERAL_HEAD_TILE_MAX
    if narrow_paged and _sm120_decode_tile_m(caps, facts) == 0:
        if facts.thd:
            return LEAD if _sm120_paged_thd_lead(facts) else TRAIL
        return LEAD if _sm120_paged_dense_q_lead(facts) else TRAIL
    if not facts.thd and facts.s_q == 1:
        units = facts.b * facts.h_kv
        paged_mla = facts.has_paged_kv and (facts.d_qk, facts.d_v) == (576, 512)  # same group shape as paged d512 (D576 transfer check)
        if _selected_d_shape(caps, facts) == (512, 512) or paged_mla:
            group = facts.h_q // max(facts.h_kv, 1)
            if group > SM120_SQ1_MAX_GQA_GROUP:
                return TRAIL if group & (group - 1) else LEAD
            if facts.has_paged_kv:
                # Paged: the group decides, not the batch (the class key cannot carry it). Holdout: 24 changed at 0.52, worst 1.02.
                half_mla = paged_mla and facts.kv_dtype == facts.dtype
                return LEAD if group >= (SM120_PAGED_SQ1_MLA_MIN_GROUP if half_mla else SM120_PAGED_SQ1_D512_MIN_GROUP) else TRAIL
            # one KV head: the b = 1, >=32-query-head win (0.44-0.85) was measured at 128k KV only.
            return LEAD if units >= SM120_SQ1_MIN_KV_UNITS or (facts.h_q >= SQ1_MQA_MIN_Q_HEADS and facts.s_kv >= SQ1_MQA_MIN_KV_TOKENS) else TRAIL
        group = facts.h_q // max(facts.h_kv, 1)
        if _selected_d_shape(caps, facts) in ((64, 64), (128, 128)) or group & (group - 1):
            return TRAIL  # d64/d128 (0.96-3.5x) and groups the tile does not divide, packed (d256: 1.00-1.44x) on cuDNN 9.27
        need = SM120_SQ1_D256_MIN_KV_UNITS if _selected_d_shape(caps, facts) == (256, 256) else SM120_SQ1_MIN_KV_UNITS
        return LEAD if units >= need else TRAIL
    if facts.window_left is not None and facts.s_q == facts.s_kv:
        return TRAIL
    return LEAD


def _in_paged_d256_prefill_domain(facts) -> bool:
    """Bounded shard derived from measured workloads; inspect only graph declarations."""
    return (
        facts.device_cc == (10, 0)
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and (facts.d_qk, facts.d_v) == (256, 256)
        and facts.has_paged_kv
        and facts.thd
        and facts.causal
        and facts.bottom_right
        and facts.window_left is None
        and not (facts.has_sink or facts.wants_stats or facts.has_epilogue_gate)
        and (facts.h_q, facts.h_kv) in PAGED_D256_PREFILL_HEADS
        and facts.page_size in PAGED_D256_PREFILL_PAGE_SIZES
        and 1 <= facts.b <= PAGED_D256_PREFILL_MAX_BATCH
        and PAGED_D256_PREFILL_MIN_Q <= facts.s_q <= facts.s_kv <= PAGED_D256_PREFILL_MAX_KV
    )


def _sm100_paged_pools_measured(facts) -> bool:
    """Pool orders the SM100 paged lead rules were measured on: HND K, or NHD K with V in the same order."""
    k_hnd = facts.k_t.get_stride()[2] < facts.k_t.get_stride()[1]
    return k_hnd or (facts.v_t is not None and not facts.v_t.get_stride()[2] < facts.v_t.get_stride()[1])


def _sm100_paged_full_square(facts) -> bool:
    """cc 10.0 / 10.3 paged bf16 full prefill (Q = KV), HND or NHD pools (module docstring): d128 GQA16 (b <= 4, S 1024-8192,
    page 16), d128 GQA 4 / 8 and d256 MHA (``SM100_PAGED_FULL_SQUARE_*``)."""
    group = facts.h_q // facts.h_kv if facts.h_kv and facts.h_q % facts.h_kv == 0 else 0
    if not (
        facts.device_cc in SM100_PAGED_D128_PREFILL_CCS
        and facts.has_paged_kv
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and facts.s_q == facts.s_kv
        and facts.causal
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening)
        and facts.k_t is not None
        and _sm100_paged_pools_measured(facts)
    ):
        return False
    wide = SM100_PAGED_FULL_SQUARE_S[0] <= facts.s_q <= SM100_PAGED_FULL_SQUARE_S[1] and facts.page_size in SM100_PAGED_FULL_SQUARE_PAGES and facts.b >= 1
    if (facts.d_qk, facts.d_v) == (128, 128):
        if group == 16:
            return 1 <= facts.b <= SM100_PAGED_GQA16_MAX_B and 1024 <= facts.s_q <= 8192 and facts.page_size == 16
        return group in (4, 8) and wide and facts.b <= SM100_PAGED_FULL_SQUARE_GQA_MAX_B
    return (facts.d_qk, facts.d_v) == (256, 256) and group == 1 and wide and facts.b <= SM100_PAGED_FULL_SQUARE_D256_MHA_MAX_B


def _sm100_paged_gqa_prefill(facts) -> bool:
    """cc 10.0 / 10.3 paged bf16 d128 GQA prefill, page 16, HND or NHD pools (module docstring): GQA16 exact or bounded;
    GQA 4 / 8 when the declared total-Q capacity is loose (``shape_overrides`` or no ``max_total_seq_len_q``)."""
    group = facts.h_q // facts.h_kv if facts.h_kv and facts.h_q % facts.h_kv == 0 else 0
    return (
        facts.device_cc in SM100_PAGED_D128_PREFILL_CCS
        and facts.has_paged_kv
        and (group == 16 or (group in (4, 8) and (bool(facts.shape_overrides) or facts.max_total_seq_len_q is None)))
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and (facts.d_qk, facts.d_v) == (128, 128)
        and 1 <= facts.b <= SM100_PAGED_GQA16_MAX_B
        and 128 < min(facts.s_q, facts.max_total_seq_len_q or facts.s_q) <= 4096
        and 2048 <= facts.s_kv <= 32768
        and facts.page_size == 16
        and facts.causal
        and facts.bottom_right
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening)
        and facts.k_t is not None
        and _sm100_paged_pools_measured(facts)
    )


def _sm100_paged_d128_prefix(facts) -> bool:
    """cc 10.0 / 10.3 paged bf16 d128 GQA prefix, S_q < S_kv, exact declaration with or without a total-Q (module docstring).
    Groups 3-7 lead up to one 128-token tile, where single-Q (S_q = 1) and multi-Q pack them whole."""
    group = facts.h_q // facts.h_kv if facts.h_kv and facts.h_q % facts.h_kv == 0 else 0
    return (
        facts.device_cc in SM100_PAGED_D128_PREFILL_CCS
        and facts.has_paged_kv
        and not facts.shape_overrides
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and (facts.d_qk, facts.d_v) == (128, 128)
        and (group in (4, 8, 16) or (3 <= group <= 7 and facts.s_q <= 128))
        and 1 <= facts.b <= SM100_PAGED_D128_PREFIX_MAX_B
        and SM100_PAGED_D128_PREFIX_Q[0] <= facts.s_q
        and facts.s_q <= SM100_PAGED_D128_PREFIX_Q[1]
        and (facts.s_q >= 16 or (facts.thd and facts.s_kv >= SM100_PAGED_D128_PREFIX_SHORT_MIN_KV))
        and facts.s_q < facts.s_kv <= SM100_PAGED_D128_PREFIX_MAX_KV
        and facts.page_size in SM100_PAGED_D128_PREFIX_PAGES
        and facts.causal
        and facts.bottom_right
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening)
        and facts.k_t is not None
    )


def _sm100_paged_d128_q1(facts) -> bool:
    """cc 10.0 / 10.3 paged bf16 / f16 d128 MHA or group-2 single-row decode without a window or sink (module docstring): a split
    candidate leads where no table entry or earlier rule decides the graph."""
    return (
        facts.device_cc in SM100_PAGED_D128_PREFILL_CCS
        and facts.h_kv > 0
        and facts.h_q in (facts.h_kv, 2 * facts.h_kv)
        and facts.has_paged_kv
        and facts.s_q == 1
        and not facts.shape_overrides
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and (facts.d_qk, facts.d_v) == (128, 128)
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening)
    )


def _sm100_paged_mha_prefill(facts) -> bool:
    """cc 10.0 / 10.3 paged bf16 / f16 MHA prefix (S_q < S_kv) with THD Q, head-major in-page K, any total-Q declaration (module
    docstring): d256 at S_q <= SM100_PAGED_MHA_PREFILL_MAX_Q, d64 within one 128-row Q tile."""
    if not (
        facts.device_cc in SM100_PAGED_D128_PREFILL_CCS
        and facts.has_paged_kv
        and facts.thd
        and not facts.shape_overrides
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and 1 <= facts.h_q == facts.h_kv <= SM100_PAGED_MHA_PREFILL_MAX_HEADS
        and 1 <= facts.b <= SM100_PAGED_MHA_PREFILL_MAX_B
        and SM100_PAGED_MHA_PREFILL_KV[0] <= facts.s_kv <= SM100_PAGED_MHA_PREFILL_KV[1]
        and 1 <= facts.s_q < facts.s_kv
        and facts.page_size in SM100_PAGED_MHA_PREFILL_PAGES
        and facts.causal
        and facts.bottom_right
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening)
        and facts.k_t is not None
        and facts.k_t.get_stride()[2] < facts.k_t.get_stride()[1]
    ):
        return False
    if (facts.d_qk, facts.d_v) == (256, 256):
        return facts.s_q <= SM100_PAGED_MHA_PREFILL_MAX_Q
    return (facts.d_qk, facts.d_v) == (64, 64) and facts.s_q <= SM100_PAGED_MHA_PREFILL_D64_MAX_Q


_SM100_PAGED_D192X128_CLASSES = frozenset(
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (192, 128), "prefill", "paged", "causal_br", False, "gqa", on_tile) for on_tile in (False, True)
)


SM100_DENSE_OVERRIDE_HOLD_CCS = frozenset({(10, 0), (10, 3)})


def _sm100_dense_override_hold(facts) -> bool:
    """Dense half-precision causal graphs with execute-time shape overrides keep FROST first, a ranking hold: below cuDNN
    9.30.0 ``backend_guard`` keeps the backend off them (``DENSE_OVERRIDE_WRONG_O_FIXED_IN``), and from 9.30.0 the order
    is not yet timed (a 148-SM cc 10.0 A/B at 350 W on 9.30.0.38 ran FROST at 0.24-1.50 of engine 10). The FROST plans
    proposed here serve every live length of a causal graph. A mask-free graph keeps its timed order: FROST declines a
    live S_kv off the 128-key tile there."""
    return bool(
        facts.shape_overrides
        and tuple(facts.device_cc or ()) in SM100_DENSE_OVERRIDE_HOLD_CCS
        and facts.causal
        and facts.window_left is None
        and not (facts.thd or facts.has_paged_kv or facts.is_fp8 or facts.is_mxfp8)
        and not (facts.has_bias or facts.has_dropout or facts.has_sink)
    )


def _sm80_dense_override_leads(spec, facts) -> bool:
    """The engine admits only dense half-precision graphs without bias, sink or window (``engines._sm80_dense_override_decline``)."""
    from .kernels.sm80.f16_k_prefetch.contract import NAME as SM80_K_PREFETCH

    return bool(facts.shape_overrides and not facts.thd and (facts.device_cc or (0,))[0] == 8 and spec.capabilities.implementation == SM80_K_PREFETCH)


def _device_scale_guarded_lead(spec, facts) -> bool:
    """A device-resident attn_scale on a row that reads it on the device leads while ``backend_guard`` keeps the backend's
    native engine off the graph (``nonpositive_scale_guarded``): the backend's plans left are its slower fallback engines."""
    from .backend_guard import nonpositive_scale_guarded

    return bool(facts.dynamic_scale and spec.capabilities.device_scale and nonpositive_scale_guarded(facts))


def _runtime_scale_behind_backend(spec, facts) -> bool:
    """A runtime attn_scale on the SM100 half D128 multi-Q and D256 lookahead rows: within 1.05x of the backend on
    TransformerEngine's THD graphs on cc 10.0 only, so the backend leads on cc 10.3."""
    from .kernels.sm100.d128_f16_multi_q.contract import NAME as SMALL_HALF_MULTI_Q
    from .kernels.sm100.d256_f16_contract import LOOKAHEAD

    return facts.dynamic_scale and facts.device_cc == (10, 3) and spec.capabilities.implementation in (SMALL_HALF_MULTI_Q, LOOKAHEAD)


def _sm100_d512_swap_ab_decode_lead(spec, facts) -> bool:
    """Paged bf16 exact-D512 single-row decode on cc 10.0 whose packed group fits the swap-AB decode tile (module
    docstring): this class leads ahead of the role-split body's generated entry."""
    from .heuristics import sm100_d512_swap_ab_geometry
    from .kernels.sm100.d256_f16_contract import SWAP_AB

    return (
        (spec.name == "sdpa_fwd_prefill_sm100" or spec.capabilities.implementation == SWAP_AB)
        and facts.device_cc == (10, 0)
        and facts.dtype == cudnn.data_type.BFLOAT16
        and facts.s_q == 1
        and facts.has_paged_kv
        and (facts.d_qk, facts.d_v) == (512, 512)
        and facts.h_q % facts.h_kv == 0
        and facts.h_q // facts.h_kv <= 16
        and sm100_d512_swap_ab_geometry(facts, True) is not None
    )


def _sm100_d192_swap_ab_decode_lead(spec, facts) -> bool:
    """Paged half D192 / V128 single-row decode the swap-AB decode tile admits (from its KV-work bound; module docstring):
    this class leads ahead of the D192 class entries."""
    from .heuristics import sm100_d192_swap_ab_geometry
    from .kernels.sm100.d256_f16_contract import SWAP_AB

    return (
        (spec.name == "sdpa_fwd_prefill_sm100" or spec.capabilities.implementation == SWAP_AB)
        and facts.s_q == 1
        and facts.h_kv > 0
        and sm100_d192_swap_ab_geometry(facts, facts.h_q != facts.h_kv) is not None
    )


def _sm100_thd_override_short_q_lead(spec, facts) -> bool:
    """Bf16 bottom-right causal D128 THD on cc 10.0 with shape overrides, nonpaged and without a total-Q bound (the device-split
    single-Q plan), declared at most SM100_THD_OVERRIDE_LEAD_MAX_DECL_S_Q query rows: leads at any declared batch (module docstring)."""
    from .heuristics import _sm100_f16

    group = facts.h_q // facts.h_kv if facts.h_kv and facts.h_q % facts.h_kv == 0 else 0
    return (
        _sm100_f16(spec.capabilities, facts)
        and not (spec.capabilities.is_fp8 or spec.capabilities.is_mxfp8)
        and facts.device_cc == (10, 0)
        and facts.dtype == cudnn.data_type.BFLOAT16
        and facts.thd
        and facts.shape_overrides
        and not facts.has_paged_kv
        and facts.max_total_seq_len_q is None
        and (facts.d_qk, facts.d_v) == (128, 128)
        and 1 <= facts.s_q <= SM100_THD_OVERRIDE_LEAD_MAX_DECL_S_Q
        and group in SM100_THD_OVERRIDE_LEAD_GROUPS
        and facts.causal
        and facts.bottom_right
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening or facts.has_epilogue_gate or facts.has_bias or facts.has_dropout)
    )


def _sm100_paged_d192x128_behind_fast_backend(facts) -> bool:
    """B200 paged d192 x 128 GQA context, in the classes whose table entries lead from S_q 256 (priced on cuDNN 9.24), trails a
    backend engine in SM100_PAGED_D192X128_FAST_BACKEND_ENGINES, on a backend that runs it here, at S_q <=
    SM100_PAGED_D192X128_FAST_BACKEND_MAX_S_Q once FROST's 128-row query tiles overflow one wave (study
    sm100_d192x128_paged_v2_20261118, its cuDNN 9.30.0.8 cells)."""
    from cudnn.sdpa import placement_table

    if facts.backend_lead_engine not in SM100_PAGED_D192X128_FAST_BACKEND_ENGINES or facts.s_q > SM100_PAGED_D192X128_FAST_BACKEND_MAX_S_Q:
        return False
    if cudnn.backend_version() < SM100_PAGED_D192X128_FAST_BACKEND_SINCE:
        return False
    key = placement_table.class_key("sdpa_fwd_prefill_sm100", facts)
    if key is None or key[:2] + ("bf16",) + key[3:] not in _SM100_PAGED_D192X128_CLASSES:
        return False
    return bool(facts.device_sm_count) and -(-facts.s_q // 128) * facts.b * facts.h_q > facts.device_sm_count


def _sm100_paged_unpacked_behind_fast_backend(facts) -> bool:
    """B200 exact paged THD d128 prefill in the `prefill_short_q` class (``placement_table._paged_unpacked_band``), MHA or a group up to
    SM100_PAGED_UNPACKED_FAST_BACKEND_MAX_GROUP, trails a backend engine in SM100_PAGED_UNPACKED_FAST_BACKEND_ENGINES on a backend
    that runs it here (from SM100_PAGED_UNPACKED_FAST_BACKEND_SINCE) once FROST's 2-CTA clusters overflow one wave; within one wave
    FROST keeps its lead."""
    if tuple(facts.device_cc or ()) != (10, 0) or facts.backend_lead_engine not in SM100_PAGED_UNPACKED_FAST_BACKEND_ENGINES:
        return False
    if (facts.d_qk, facts.d_v) != (128, 128):  # d64 keys its own `prefill_short_q` class
        return False
    if not facts.h_kv or facts.h_q % facts.h_kv or facts.h_q // facts.h_kv > SM100_PAGED_UNPACKED_FAST_BACKEND_MAX_GROUP:
        return False
    if cudnn.backend_version() < SM100_PAGED_UNPACKED_FAST_BACKEND_SINCE:
        return False
    from cudnn.sdpa import placement_table

    key = placement_table.class_key("sdpa_fwd_prefill_sm100", facts)
    if key is None or key[4:6] != ("prefill_short_q", "paged"):  # exact paged only: a bounded declaration keys its own class
        return False
    return bool(facts.device_sm_count) and placement_table.PAGED_UNPACKED_CLUSTER_CTAS * facts.b * facts.h_q > facts.device_sm_count


def _sm100_window_decode_single_q_trails(facts) -> bool:
    """cc 10.0 windowed paged single-row D128 decode in the single-Q class on the KV tile (``placement_table`` key `gqa`, off-tile
    False): FROST trails when its first plan reduces a KV split in a second launch, when the in-launch fold of a split saves fewer
    than SM100_WINDOW_DECODE_FOLD_STEPS of the visible KV tiles per CTA, or, behind a lead engine in
    SM100_WINDOW_DECODE_FAST_BACKEND_ENGINES on a backend from SM100_WINDOW_DECODE_FAST_BACKEND_SINCE, when the launch spans
    SM100_WINDOW_DECODE_FAST_BACKEND_WAVES or more waves (study sm100_window_decode_v930_20261230)."""
    if tuple(facts.device_cc or ()) != (10, 0) or facts.s_q != 1 or facts.window_left is None:
        return False
    from cudnn.sdpa import placement_table

    key = placement_table.class_key("sdpa_fwd_prefill_sm100", facts)
    if key is None or key[3:] != ((128, 128), "q1", "paged", "window", False, "gqa", False):
        return False
    from .heuristics import planned_plan

    plan = planned_plan(facts)
    if plan is None:
        return False
    split = getattr(plan[1], "split_kv", None) or 1
    if split > 1:
        if not getattr(plan[1], "cluster_reduce", None):
            return True
        visible = -(-min(facts.s_kv, facts.window_left + 1) // 128)
        if visible - -(-visible // split) < SM100_WINDOW_DECODE_FOLD_STEPS:
            return True
    return (
        facts.backend_lead_engine in SM100_WINDOW_DECODE_FAST_BACKEND_ENGINES
        and cudnn.backend_version() >= SM100_WINDOW_DECODE_FAST_BACKEND_SINCE
        and bool(facts.device_sm_count)
        and facts.b * facts.h_kv * split >= SM100_WINDOW_DECODE_FAST_BACKEND_WAVES * facts.device_sm_count
    )


def _paged_thd_q1_ahead_of_eng10(spec, facts) -> bool:
    """A THD graph of a PAGED_THD_Q1_AHEAD_OF_ENG10 class on a backend that runs its lead eng10 (from PAGED_THD_Q1_ENG10_RUNS_SINCE).
    Padded-Q paged decode keys into the same classes but was not timed."""
    if facts.backend_lead_engine != 10 or not (facts.thd and facts.has_paged_kv) or facts.s_q != 1:
        return False
    if cudnn.backend_version() < PAGED_THD_Q1_ENG10_RUNS_SINCE:
        return False
    from cudnn.sdpa import placement_table

    return placement_table.class_key(spec.name, facts) in PAGED_THD_Q1_AHEAD_OF_ENG10


def _thd_q1_behind_fast_backend(facts) -> bool:
    """A native nonpaged THD graph with one query row behind a backend engine in THD_Q1_FAST_BACKEND_ENGINES, or behind an eng10 the
    backend cannot run (THD_Q1_ENG10_UNRUN_CCS before THD_Q1_ENG10_RUNS_SINCE, where it runs eng8). A launch its row splits over KV
    (``placement_table._sm100_thd_split``) trails below THD_Q1_FAST_BACKEND_SPLIT_MIN_KV, and at any length when only the
    short-cache halving split it (``heuristics.sm100_q1_short_kv_split``: two halves of fewer than eight KV tiles on an overfull or
    short launch, still behind such an engine); an unsplit one trails in the classes of THD_Q1_BEHIND_FAST_BACKEND_KEYS
    (THD_Q1_BEHIND_UNRUN_ENG10_KEYS behind the unrun eng10), and so does a cc 10.3 one the short-Q overfull or short_q halving split,
    keyed as the unsplit tile it replaces."""
    cc = tuple(facts.device_cc or ())
    row = THD_Q1_FAST_BACKEND_ROWS.get(cc)
    if row is None or facts.s_q != 1 or not facts.thd or facts.has_paged_kv:
        return False
    runs_eng8 = cc in THD_Q1_ENG10_UNRUN_CCS and facts.backend_lead_engine == 10 and cudnn.backend_version() < THD_Q1_ENG10_RUNS_SINCE
    if facts.backend_lead_engine not in THD_Q1_FAST_BACKEND_ENGINES and not runs_eng8:
        return False
    from cudnn.sdpa import placement_table

    key = placement_table.class_key(row, facts)
    if placement_table._sm100_thd_split(row, facts):
        from .heuristics import sm100_legacy_policy_spec, sm100_short_q_split_reason

        reason = sm100_short_q_split_reason(sm100_legacy_policy_spec(row).capabilities, facts)
        if reason == "short_kv":
            return True
        if not (cc == (10, 3) and reason in ("overfull", "short_q")):
            return (facts.d_qk, facts.d_v) in ((64, 64), (128, 128)) and facts.s_kv < THD_Q1_FAST_BACKEND_SPLIT_MIN_KV.get(cc, 0)
        # This halving was never timed against such an engine: the launch keeps the verdict of the unsplit tile it replaces.
        key = key[:8] + ("gqa" if key[8] == "gqa_split" else key[8],) + key[9:]
    keys = THD_Q1_BEHIND_FAST_BACKEND_KEYS if facts.backend_lead_engine in THD_Q1_FAST_BACKEND_ENGINES else THD_Q1_BEHIND_UNRUN_ENG10_KEYS
    return key in keys


def _place_sm100_f16(caps: Capabilities, facts, knobs=None) -> str:
    from .heuristics import _prefer_thd_pack_gqa, nonpaged_thd_split_choice, paged_thd_split_choice, sm100_paged_tail_split_domain

    if facts.device_cc == (11, 0):
        return TRAIL  # Thor: offered after the backend plans
    unsplit = hasattr(knobs, "split_kv") and knobs.split_kv in (None, 1)
    # The prepared single-CTA split removes the underfilled paged D128 launch, and the packed split the underfilled
    # D64 / D256 one. Placement and the concrete split share one bounded rule; skip split-only LEAD checks when
    # placing an explicitly unsplit candidate plan.
    if not unsplit and paged_thd_split_choice(caps, facts)[0] > 1:
        return LEAD
    if facts.d_qk == 256 and facts.h_q == facts.h_kv and sm100_paged_tail_split_domain(caps, facts):
        # Unsplit too: FROST's D256 pair tile ran 0.45-0.51 of the backend on every MHA prefix of study sm100_paged_split_v2_20261112.
        return LEAD
    if not unsplit and nonpaged_thd_split_choice(caps, facts)[0] > 1:
        return LEAD
    if not unsplit and getattr(knobs, "split_kv", None) not in (None, 1) and _sm100_paged_d128_q1(facts):
        return LEAD
    if _sm100_paged_gqa_prefill(facts) or _sm100_paged_full_square(facts) or _sm100_paged_d128_prefix(facts) or _sm100_paged_mha_prefill(facts):
        return LEAD
    dense = not facts.thd
    if dense and 2 <= facts.s_q <= DECODE_SHAPED_MAX_S_Q:
        return LEAD  # the backend's multi-token path is prefill-class at every cache length
    flavor = _selected_d_shape(caps, facts)
    if dense and facts.s_q == 1:
        units = facts.b * facts.h_kv
        if flavor == (576, 512):
            # Paged bf16 D576x512 MLA decode beyond the generated table (study sm100_d576_decode_20261027 measured cc 10.0
            # with exact declarations): the #1933 floor keeps its extrapolation to other SM100-row parts and bounded
            # declarations until a study measures them. Dense K/V, windows and sinks were not measured.
            measured = facts.has_paged_kv and facts.dtype == cudnn.data_type.BFLOAT16 and facts.window_left is None and not facts.has_sink
            return LEAD if measured and facts.h_q * facts.b * facts.s_kv >= SQ1_D576_MIN_WORK else TRAIL
        if facts.has_paged_kv and flavor == (512, 512):
            # Fallback where placement_table has no entry (other SM100-row parts, unmeasured features): the 2026-10-07
            # FlashInfer-shape measurement (b 8, KV <= 4096: 77.8 vs 65.1 us) trailed; on cc 10.0 the generated entry
            # (study sm100_d512_paged_decode_b100_20261030) leads past a cost threshold.
            return TRAIL
        if flavor in ((256, 256), (512, 512)) and _synth_kv_padding(caps, facts):
            # S_kv off the KV tile cannot split; unsplit small launches lose (b3 h_kv=1: 1.98x d512, d256 12 units: 2.03x).
            return LEAD if units >= (SQ1_D512_UNSPLIT_MIN_UNITS if flavor == (512, 512) else SQ1_MIN_KV_UNITS) else TRAIL
        if flavor == (512, 512):
            need = SQ1_D512_MIN_KV_TOKENS_WIDE if facts.h_q >= SQ1_D512_WIDE_Q_HEADS else SQ1_D512_MIN_KV_TOKENS_NARROW
            return LEAD if units * facts.s_kv >= need * (2 if units == 1 else 1) else TRAIL
        if flavor == (256, 256):
            if units >= SQ1_MIN_KV_UNITS:
                return LEAD
            if units >= SQ1_SMALL_BATCH_MIN_UNITS and units * facts.s_kv >= SQ1_SMALL_BATCH_MIN_KV_TOKENS:
                return LEAD
            return TRAIL
        return TRAIL  # d64 / d128 / d192: the backend decode engine is ahead (1.04-2.4x)
    # prefill-shaped
    if _in_paged_d256_prefill_domain(facts) or _d128_one_decode_tile_wave(caps, facts):
        return LEAD
    if (
        facts.thd
        and not facts.has_paged_kv
        # Measured domain only: a 32-token window ran 2.7x slower packed.
        and facts.bottom_right
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening)
        and facts.s_kv > THD_PACKED_MIN_KV_TOKENS
        and (
            facts.h_q * min(facts.b * facts.s_q, facts.max_total_seq_len_q or facts.b * facts.s_q)
            >= THD_PACKED_MIN_Q_ROWS_PER_SM * (facts.device_sm_count or 148)
            or (
                min(facts.s_q, -(-(facts.max_total_seq_len_q or facts.b * facts.s_q) // facts.b)) >= THD_PACKED_LONG_Q
                and facts.s_kv >= THD_PACKED_LONG_Q_MIN_KV
            )
        )
        and (facts.h_q != 2 * facts.h_kv or facts.s_kv >= THD_PACKED_GQA2_MIN_KV_TOKENS)
        and _prefer_thd_pack_gqa(caps, facts)
    ):
        return LEAD  # unsplit packed causal GQA2/4/8/16
    if (
        # nonpaged THD, exact d256 BF16, bottom-right causal, integral GQA or MHA, no window, sink or right band
        # (module docstring, "nonpaged THD, exact d256").
        facts.thd
        and not facts.has_paged_kv
        and facts.dtype == cudnn.data_type.BFLOAT16
        and (facts.d_qk, facts.d_v) == (256, 256)
        and facts.causal
        and facts.bottom_right
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening or facts.has_epilogue_gate)
        and facts.h_kv > 0
        and facts.h_q % facts.h_kv == 0  # integral GQA or MHA
        and facts.s_q >= NONPAGED_D256_THD_MIN_Q
        and facts.s_kv > THD_PACKED_MIN_KV_TOKENS
    ):
        return LEAD  # unsplit d256 THD prefill
    if (
        # nonpaged BF16 d128 causal THD with one Q head per KV head (unpacked): a declared cache of at least
        # NONPAGED_D128_MHA_THD_MIN_KV_TOKENS and Q rows that fill the SMs or NONPAGED_D128_MHA_THD_MIN_TOKENS per sequence,
        # on the measured parts
        facts.thd
        and not facts.has_paged_kv
        and facts.dtype == cudnn.data_type.BFLOAT16
        and (facts.d_qk, facts.d_v) == (128, 128)
        and facts.h_q == facts.h_kv
        and facts.causal
        and _thd_declared_without_prefix(facts)  # either diagonal alignment
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening or facts.has_epilogue_gate)
        and facts.device_cc in NONPAGED_D128_MHA_THD_CCS
        and facts.s_kv >= NONPAGED_D128_MHA_THD_MIN_KV_TOKENS
        and _thd_declared_tokens_per_sequence(facts) >= NONPAGED_D128_MHA_THD_MIN_TOKENS
    ):
        return LEAD  # unpacked causal MHA d128 THD
    if (
        # nonpaged BF16 d64 causal THD (unpacked, any whole-number Q/KV head ratio): declared Q rows that fill the SMs or
        # at least NONPAGED_D64_THD_MIN_TOKENS per sequence, on the measured parts
        facts.thd
        and not facts.has_paged_kv
        and facts.dtype == cudnn.data_type.BFLOAT16
        and (facts.d_qk, facts.d_v) == (64, 64)
        and facts.h_kv > 0
        and facts.h_q % facts.h_kv == 0
        and facts.causal
        and _thd_declared_without_prefix(facts)  # either diagonal alignment
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening or facts.has_epilogue_gate)
        and facts.device_cc in NONPAGED_D64_THD_CCS
        and facts.s_kv >= NONPAGED_D64_THD_MIN_TOKENS
        and _thd_declared_tokens_per_sequence(facts) >= NONPAGED_D64_THD_MIN_TOKENS
    ):
        return LEAD  # unpacked causal d64 THD
    if _d512_thd_prefill(facts):
        return LEAD
    if facts.thd or facts.has_paged_kv or (facts.window_left is not None and not _d512_swa(facts)):
        return TRAIL
    if flavor == (512, 512):  # exact or envelope-served (d320-d448: 0.32-0.65)
        return LEAD if facts.s_kv >= SHORT_QUERY_MIN_KV_TOKENS or facts.b * facts.h_q * facts.s_q >= D512_PREFILL_MIN_Q_ROWS else TRAIL
    if (facts.d_qk, facts.d_v) not in caps.d_shapes:  # envelope widths below d512: unmeasured
        return TRAIL
    chunked = facts.s_q < facts.s_kv and facts.s_kv >= CHUNKED_MIN_KV_TOKENS
    if _q_tiles(facts) <= CHUNKED_MAX_Q_TILES and (chunked or facts.s_kv >= CHUNKED_SQUARE_MIN_KV_TOKENS):
        return LEAD
    if flavor == (256, 256) and facts.causal and chunked:
        return LEAD  # d256 chunked at any launch size: 0.90-0.99 (2 of ~45 cells 1.00-1.04)
    return TRAIL
