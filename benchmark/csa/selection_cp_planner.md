# Profile-free packed CSA selection

The planner runs once per packed microbatch. It counts query/block pairs from the document boundaries and uses the declared communication domains in CP-group rank order. It does no device probing or trial collectives. Hardware-calibrated profile files are deferred to a future extension.

## Decision rule

1. Sum the number of complete visible blocks over each rank's token positions. Add `top_k_blocks` units per query for per-row work. The largest source-rank total is the contiguous baseline. Stop if even perfect balance (the group mean), including the multi-domain allowance below, reaches 90% of the baseline.
2. Pair lightly and heavily loaded source ranks within each domain, then consider pairing across the group. Exchange trailing block-aligned halves of long-document fragments. For mixed packs also consider moving only surplus long-document work. Visit overloaded ranks in descending load order, visit their long fragments in descending end position, and choose block-aligned suffixes by binary search on exact causal work. Each transfer is bounded by the donor’s surplus over the mean, the receiver’s deficit and its remaining row capacity. Evaluate this assignment within domains and across the group. Short documents stay with their source. For compact packs also consider per-document zigzag. Discard candidates above the destination-row cap or below the minimum new fragment size.
3. Score peak compute and the ordered routing/return phase separately. The implementation counts outgoing and incoming payload per endpoint, aggregate external payload per domain, the busiest peer count, and staging that includes retained rows. It weights bytes more heavily across domains. These weights express preferences in candidate-equivalent units and do not require machine-specific latency inputs.
4. Normalize to contiguous. Migration requires a score below 0.90. For each domain compute its mean source-rank work. If the group mean is at least 90% of the largest domain mean, use a maximum cross-domain margin of 10%. Otherwise the most loaded domain has excess work that local transfers cannot share, and the maximum margin is 5%. Multiply the margin by `min(1, 2 × cross_domain_rows / total_rows)`. Apply it against the best admitted local layout for each crossing candidate. A few cross-domain suffixes thus need a smaller advantage than a half-pack exchange.

For a mixed pack with a declared fast domain, auto also considers pairing early and late pieces of dominant documents. A document qualifies when its length is at least twice the long-document split threshold and each of its `2 × CP` pieces clears the minimum fragment size. Shorter spans retain their owners. Candidate construction is bounded by the same span-count limit as compact-pack zigzag. The planner checks actual destination loads and the row cap. The cost premium for pairing early and late queries must fit 10% of the mean source-rank work and the same migration and domain guards. The plan reports `long-zigzag` when it retains shorter documents and `zigzag` when it stripes the entire pack.

The routing score adds the maximum endpoint charge, shared external traffic, staging and peer startups. The endpoint coefficient is 0.25 units per routed byte, halved when an endpoint retains at least half of both its source and destination rows. The external charge uses the busiest domain's maximum inbound or outbound volume per member rank, at 0.5 units per byte for a shared fast domain and 2 for a singleton. This approximates parallel injection without requiring a link inventory. Domains with fewer active links than member ranks can have a higher actual cost. The staging estimate includes all rows for dense endpoints and moved rows plus one eighth of retained rows for sparse endpoints. It carries 0.125 units per payload byte. Startup costs are 2²³ units per nonidentity round trip and 2¹⁹ per peer at the busiest endpoint. These dimensionless coefficients express relative preferences.

A multi-domain search starts only if perfect balance can still clear the migration margin after reserving a copy allowance for the largest source shard. It uses the Q/weights plus ID/score payload per row and the local byte coefficient. Single-document pairing uses the external coefficient when domain means are skewed, as balancing those means requires exchanging whole half-shards across domains. A relative imbalance among short documents can therefore stay local. For each candidate the external charge also accounts for the busiest individual sender or receiver. Concentrating the same cross-domain payload on fewer ranks can increase this charge. A layout with a peerless rank requires the split-size collective; multi-domain candidates then carry an extra local shard copy allowance.

For routes that retain at least half of the pack, prepare first checks whether every rank has a peer and at most eight off-rank ranges and eight local copies. Adjacent ranges coalesce when their source and destination both agree. The two inputs share one batch of point-to-point operations, as do the two returned outputs. Other layouts use split-size all-to-all. On this path sparse endpoints with at most 24 coalesced copy and wire ranges use local slice copies for retained rows and contiguous views or compact buffers for peer payload. More fragmented endpoints use the full permutation. The heuristic does not model instantaneous fabric contention, protocol changes or every native-window launch.

## Nsight Systems observations

Single node, B300 CP8, BF16 Q/K/weights, 64 index heads, D128, Top-K 512, compression ratio 4. Nsight Systems 2025.4.1 recorded all eight ranks with CUDA and NVTX tracing. Each range enclosed one warmed forward and a final device synchronization. The table gives minimum–maximum per-rank sums of GPU kernel durations in that range. NCCL residence includes waits for peers. Separate rank extrema need not occur at the same time.

| Pack (tokens) | Layout | Native indexer and Top-K (ms) | NCCL SendRecv (ms) |
| --- | --- | ---: | ---: |
| 32,768 | Contiguous | 0.068–0.417 | 0 |
| 32,768 | Zigzag | 0.233–0.256 | 0.500–0.575 |
| 262,144 | Contiguous | 1.984–29.530 | 0 |
| 262,144 | Zigzag | 13.607–15.615 | 2.806–4.704 |

The short case saves about 0.16 ms on the busiest native kernel path. Even the smallest NCCL sum exceeds that saving. At 262,144 tokens the compute imbalance is large enough to pay for the exchange. The highest per-rank scoring-kernel sum drops from 22.52 to 11.38 ms and the Top-K kernel sum from 7.01 to 4.24 ms. An exploratory 65,536-token case was close to the crossover. The heuristic originally admitted a paired layout at cost 0.942, which took 1.77 ms versus 1.71 ms for contiguous. The 10% margin was fixed before the separate benchmark below.

A second trace at 196,608 tokens compared the selected rank-paired layout on the same inputs as both fixed layouts. Peak per-rank native work was 15.566 ms contiguous, 8.753 ms paired and 8.552 ms zigzag. NCCL kernel residence peaked at 2.336 ms paired and 3.202 ms zigzag. Both redistributions cut the compute tail, and pairing retained more locality.

## Single-document crossover in auto

For a single document with equal block-aligned chunks, the rank-paired layout assigns the same early/late chunk pairs as fixed zigzag, up to a permutation of destination ranks. Canonical zigzag may move more rows. Its compute grows quadratically with document length, while the additional payload grows linearly. Auto now prefers the canonical assignment when its extra route fits 5% of mean work, its actual relative score is within 5% of the otherwise chosen layout, and it clears capacity, fragment and domain checks.

For length `L`, group size `P` and round-trip bytes per query `B`, the extra route allowance uses `(L / (2P)) * B * byte_cost + min(3, P-1) * peer_startup`. The comparator is 5% of mean query/block work including the per-query Top-K term. The peer count is a conservative allowance for split boundaries. The full routing score separately evaluates the actual peers and shared-domain traffic. In the earlier single-domain CP8 study with ratio 4, H64/D128, BF16 weights and Top-K 512, the host decision changed between 412,940 and 412,944 tokens. Those values refer to the routing model used for that study. The available GPU samples bracket this modeled crossover: on B300 CP8, 393,216 tokens measured 40.07 ms paired and 41.05 ms zigzag, whereas 524,288 measured 73.27 ms paired and 71.63 ms zigzag in the experiments below.

### Two-node B200 CP16 crossover

Two eight-rank domains used the same BF16 H64/D128 queries, weights and keys, ratio 4, Top-K 512 and 512 MiB candidate budget. The following selection-forward measurements include redistribution and result return. Each entry is the median of 12 synchronized critical-rank samples after three warmups. Rank pairing retains half of this block-aligned document at each query owner.

| Document tokens | Contiguous (ms) | Rank pairing, batched P2P (ms) | Fixed zigzag, split-size collective (ms) |
| ---: | ---: | ---: | ---: |
| 131,072 | 3.73 | 6.80 | 12.79 |
| 262,144 | 15.16 | 16.97 | 29.31 |
| 524,288 | 69.47 | 52.81 | 79.06 |
| 1,048,576 | 339.58 | 210.32 | 273.67 |

At 1,048,576 tokens the canonical zigzag assignment took 233.03 ms even with batched P2P in a separate transport control in the same run. The assignment of early and late pieces to physical owners matters independently of the choice of communication primitive.

## B200 CP16 packed selection forward

Two eight-GPU nodes ran 31 packs of 1,048,576 tokens each. The contiguous, zigzag and new auto columns use commit `79b119e3a`. The previous auto uses `269d4ea07`. All four modes share the native indexer at `d82323e64`, the same inputs, caller-provided outputs and compact candidate budget. The parameters were BF16 H64/D128, BF16 weights, ratio 4, Top-K 512, a 1,024-token minimum new fragment and 512 MiB of candidate scratch. Each node was declared as one fast domain.

Each mode ran three warmups. Eight measured rounds rotated the four modes in a balanced order. For each observation the driver synchronized the device and took the maximum wall time across the 16 ranks before computing P50. Times cover Q/weight routing, native selection and returning IDs/scores to the query owners. Pooling, gathering keys, main attention and backward run outside this measurement. Every rank checked sampled rows against the contiguous native indexer for each pack.

| Pack family | Contiguous | Fixed zigzag | Previous auto | New auto | Best static per pack | Latency reduction vs. best static |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 31 | 1,760.49 ms | 2,059.00 ms | 1,943.38 ms | 1,021.34 ms | 1,550.60 ms | 34.13% |
| 6 fixed-count mixed | 484.42 ms | 458.22 ms | 633.95 ms | 275.28 ms | 432.04 ms | 36.28% |
| 15 held-out | 641.50 ms | 850.48 ms | 659.28 ms | 353.67 ms | 575.28 ms | 38.52% |

The table sums one P50 per pack. Picking the faster static method separately for each pack gives a stronger reference than fixing one layout for the full suite. Auto retained contiguous ownership for 16 packs and used bounded batched P2P for the other 15. Its largest slowdown against the faster static method was 0.61% (0.13 ms) on the 512-document, four-long pack. Cases where auto and fixed contiguous select the same layout exercise the same forward path.

On that four-long pack, the previous and new auto both moved 110,328 rows between ranks, all within nodes. Selection fell from 68.42 ms to 21.72 ms with the new transport. A separate Nsight Systems control held the global suffix layout fixed instead: on rank 14 the NCCL kernel durations fell from 43.58 ms with split-size all-to-all to 17.81 ms with batched P2P. Scoring plus Top-K stayed near 7.7 ms on that rank. NCCL durations include peer waits.

Across the 31 new auto plans, one preparation per pack summed to 180.56 ms, including 132.96 ms in the host layout/window builder (maximum rank for each metric). Maximum reported workspace was 2.40 GiB. Reusing each plan across 32 sequential layers gives an estimated preparation share of 0.55%, calculated as `sum(prepare) / (sum(prepare) + 32 * sum(forward P50))`. Preparation was sampled once in fixed order; the throughput comparison uses the interleaved forward observations above.

<details>
<summary>All 31 packs, critical-rank P50 in milliseconds</summary>

| THD pack | Contiguous | Fixed zigzag | Previous auto | New auto | Auto layout |
| --- | ---: | ---: | ---: | ---: | --- |
| single | 339.641 | 276.041 | 340.799 | 210.761 | rank-paired |
| uniform | 3.335 | 32.041 | 3.279 | 3.277 | contiguous |
| near-uniform | 3.488 | 30.049 | 3.381 | 3.358 | contiguous |
| 20s2l | 141.527 | 143.275 | 141.372 | 89.015 | domain-long-tail |
| power-law | 131.782 | 104.092 | 146.681 | 71.382 | long-tail |
| count-uniform-256 | 1.550 | 30.060 | 1.519 | 1.508 | contiguous |
| count-uniform-1024 | 0.984 | 33.613 | 0.919 | 0.922 | contiguous |
| count-near-uniform-512 | 1.175 | 30.771 | 1.132 | 1.124 | contiguous |
| count-tiny-mix-512 | 3.455 | 34.511 | 3.472 | 3.402 | contiguous |
| count-tiny-mix-1000 | 7.636 | 35.842 | 7.588 | 7.643 | contiguous |
| count-mixed-256-1long | 169.903 | 135.713 | 153.830 | 78.049 | long-tail |
| count-mixed-512-2long | 53.802 | 59.146 | 84.580 | 37.333 | long-tail |
| count-mixed-1000-1long | 124.311 | 115.570 | 115.687 | 60.697 | long-tail |
| count-mixed-512-4long | 21.591 | 42.437 | 68.419 | 21.724 | domain-long-tail |
| count-mixed-512-2long-ascending | 55.302 | 54.395 | 100.711 | 38.200 | long-tail |
| count-mixed-512-2long-descending | 59.508 | 50.964 | 110.725 | 39.276 | long-tail |
| heldout-lognormal-257-seed20261114 | 3.040 | 32.814 | 2.984 | 2.916 | contiguous |
| heldout-lognormal-1000-seed20261114 | 4.875 | 35.638 | 4.875 | 4.872 | contiguous |
| heldout-jittered-768-seed20261114 | 1.052 | 31.907 | 1.008 | 1.005 | contiguous |
| heldout-tiny-tail-768-seed20261114 | 47.530 | 56.846 | 66.386 | 30.286 | domain-long-tail |
| heldout-trimodal-513-seed20261114 | 105.089 | 101.939 | 108.315 | 64.033 | long-tail |
| heldout-lognormal-257-seed20261115 | 8.082 | 32.025 | 7.973 | 7.978 | contiguous |
| heldout-lognormal-1000-seed20261115 | 7.293 | 33.738 | 7.243 | 7.221 | contiguous |
| heldout-jittered-768-seed20261115 | 1.066 | 32.857 | 1.023 | 1.043 | contiguous |
| heldout-tiny-tail-768-seed20261115 | 77.536 | 67.086 | 86.560 | 36.490 | long-tail |
| heldout-trimodal-513-seed20261115 | 97.609 | 103.804 | 103.522 | 59.790 | long-tail |
| heldout-lognormal-257-seed20261116 | 7.008 | 34.011 | 6.963 | 7.032 | contiguous |
| heldout-lognormal-1000-seed20261116 | 7.433 | 35.736 | 7.349 | 7.382 | contiguous |
| heldout-jittered-768-seed20261116 | 1.035 | 31.845 | 0.998 | 0.994 | contiguous |
| heldout-tiny-tail-768-seed20261116 | 114.421 | 83.780 | 111.044 | 48.428 | long-tail |
| heldout-trimodal-513-seed20261116 | 158.431 | 136.452 | 143.037 | 74.201 | long-tail |

</details>

## Independent B300 CP8 comparison

The eight packed shapes below were timed without Nsight on the original profile-free heuristic (commit `b623cddc1`, before the single-document crossover preference). Each value is milliseconds per warm selection forward, with nine repetitions per mode on identical activations. The baseline uses the native fused indexer from develop through contiguous CP ownership. The best measured value per row uses the three modes shown.

| Document lengths (tokens) | Contiguous | Zigzag | Heuristic | Selected layout | Gap to best |
| --- | ---: | ---: | ---: | --- | ---: |
| 24,576 | 0.393 | 0.767 | 0.408 | contiguous | 3.88% |
| 98,304 | 3.847 | 3.411 | 3.233 | rank-paired | 0.00% |
| 196,608 | 16.470 | 11.025 | 10.566 | rank-paired | 0.00% |
| 524,288 | 130.716 | 71.631 | 73.273 | rank-paired | 2.29% |
| 15 × 8,192 + 8,196 | 0.518 | 1.353 | 0.541 | contiguous | 4.51% |
| 3,072, 20,480, 147,456 | 10.227 | 7.437 | 7.302 | zigzag | 0.00% |
| 524,288, 128, 2,048, 131,072, 391,040 | 238.167 | 114.226 | 118.283 | zigzag | 3.55% |
| 3 × (32,768 + 65,536) | 6.162 | 6.439 | 6.171 | contiguous | 0.15% |

Summing the eight medians gives 219.78 ms for the heuristic and 214.03 ms for the per-case best, a 2.69% gap. The median per-case gap is 1.22% and the maximum is 4.51%. Fixed contiguous totals 406.50 ms, fixed zigzag totals 216.29 ms. The two largest packs dominate these sums. Fixed zigzag wins the aggregate by 1.61% over the heuristic when expressed as heuristic overhead relative to zigzag. Seven packs select the same layout as the fastest measured mode. At 524,288 tokens rank pairing trails zigzag by 2.29%. Repeated timings of the same layout account for some observed differences, including the largest percentage gap on the near-uniform pack.

A four-layer training check on the 196,608-token pack compared outputs, KL and seven gradients with contiguous. Warm median complete forward/backward time over three repeats was 288.22 ms contiguous, 260.70 ms zigzag and 258.46 ms rank-paired. Caller workspace rose from 512 MiB contiguous to 1,403 MiB paired. Shared scratch was reused across layers.

## Mixed 1M-token packs

On the [cuLA #140 packs](https://github.com/inclusionAI/cuLA/blob/8ceeabdedbac76700c339a80e51b7ad9eb40cc3f/docs/results/csa_cp_1m_local_copy_20261117.json), long-tail balancing was selected for all six fixed-count mixed packs and all six held-out tiny-tail/trimodal packs. The following B300 CP8 measurements compare the previous auto policy and long-tail auto in the same run. Values are mean synchronized forward milliseconds over two warm observations with reversed order, taking the maximum rank per observation. All layouts used the same BF16 inputs, ratio 4, Top-K 512, a 1,024-token new-fragment floor and one fast domain.

| Pack | Previous auto | Long-tail auto |
|---|---:|---:|
| count-mixed-512-4long | 28.05 | 21.55 |
| count-mixed-512-2long-descending | 63.47 | 39.05 |
| heldout-tiny-tail-768-seed20261115 | 89.34 | 45.51 |

The four-long-document pack moved 89,480 rows with this assignment. The same score and migration threshold that previously retained contiguous now admit the lower-traffic layout.

## Paired timing of identical layouts

Three B300 CP8 cases originally measured 3–6% slower under auto despite choosing the same layout as a fixed policy. The follow-up used the same merged Python source (PR head `4fee05191`, develop `d82323e64`), one fast domain, BF16 H64/D128, ratio 4 and Top-K 512. On every rank, the plans had identical routing, permutations, key rows, native windows and scratch requirements.

| Scope | Document lengths (tokens) | Layout from both policies | Fixed P50 (ms) | Auto P50 (ms) | Auto latency change |
| --- | --- | --- | ---: | ---: | ---: |
| Selection forward | 24,576 | contiguous | 0.3811 | 0.3819 | +0.22% |
| Selection forward | 524,288 | zigzag | 74.9950 | 74.9472 | -0.06% |
| Four-layer forward/backward | 516, 512 | contiguous | 11.6775 | 11.6409 | -0.31% |

Each case used the same activations and scratch for both plans. After warm-up, each of 20 rounds ran the fixed plan twice (F0, F1) and the auto plan twice (A0, A1). Each label occupied each execution position five times. The two labels for each plan also serve as a same-object timing control. Each timed call used synchronized wall time on the slowest rank. Each policy’s P50 is the median of its 40 calls, excluding preparation. The [per-round timings and execution order](results/selection_cp_b300_cp8_matched_layout.csv) give the inputs to these medians.

With balanced order, the three auto medians were within 0.32% of their fixed equivalents. The original gaps did not repeat systematically, so these cases do not justify changing the migration thresholds.

## Reproduction

Use `bench_selection_cp_layouts.py` with one `--lengths` list per pack. The benchmark uses shared activations and caller-owned output and scratch, warms each layout, rotates the order, synchronizes every forward, and reports the median of the per-iteration maximum over ranks. The selection measurements exclude preparation, pooling, key gather, attention and backward. If a fixed zigzag exceeds the production destination-row cap, the benchmark records the skipped mode and continues timing the feasible layouts. For example, eight four-token documents on CP8 send all 32 zigzag rows to one rank against a cap of eight. The benchmark prints preparation separately. The first preparation in a fresh process can include device initialization.

```bash
torchrun --standalone --nproc-per-node=8 benchmark/csa/bench_selection_cp_layouts.py \
    --rank-domain-ids 0 0 0 0 0 0 0 0 --lengths 98304 --lengths 196608 --repeats 9
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o selection \
    torchrun --standalone --nproc-per-node=8 benchmark/csa/bench_selection_cp_layouts.py \
    --rank-domain-ids 0 0 0 0 0 0 0 0 --lengths 32768 --lengths 262144 --nvtx
```

For the mixed 1M-token comparison, pass `--min-chunk-tokens 1024`, eight zero domain IDs and the selected case’s original `lengths` from the linked results file. To compare a previous revision, use the same benchmark driver with each FE checkout.

## Larger process groups

Host replay used CP32 and CP64 with balanced documents, a 2,097,152-token document, a mixed 1,048,576-token pack, and 2,048 short documents. It covered one fast domain, interleaved eight-rank domains and unknown domains. With interleaved domains the long and mixed packs selected domain-local pairing in both group sizes. The balanced and short packs retained contiguous ownership. In the long-document routing test all send/receive counts matched across the virtual ranks and all moved rows stayed within their declared domain.

Across the twelve cases per group size, the median rank-0 host plan construction over five repetitions ranged from 0.17–5.05 ms for CP32 and 0.29–5.02 ms for CP64. These are host timings for preparing one rank's metadata. These host tests do not measure cross-domain bandwidth or CP32/64 latency. The score currently assumes equal compute throughput across the group.
