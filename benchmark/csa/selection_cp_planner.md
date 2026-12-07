# Profile-free packed CSA selection

The planner runs once per packed microbatch. It counts query/block pairs from the document boundaries and uses the declared communication domains in CP-group rank order. It does no device probing or trial collectives. The calibrated planner remains available through `cost_model`.

## Decision rule

1. Sum the number of complete visible blocks over each rank's token positions. Add `top_k_blocks` units per query for per-row work. The largest source-rank total is the contiguous baseline. Even perfect balancing cannot improve on the mean, so stop if the mean is at least 90% of the baseline.
2. Pair lightly and heavily loaded source ranks within each domain, then consider pairing across the group. Exchange trailing block-aligned halves of long-document fragments. Short documents stay with their source. For compact packs also consider per-document zigzag. Discard candidates above the destination-row cap or below the minimum new fragment size.
3. Score peak compute and the ordered routing/return phase separately. The implementation counts outgoing and incoming payload per endpoint, aggregate external payload per domain, the busiest peer count, and staging that includes retained rows. It weights bytes more heavily across domains. These weights express preferences in candidate-equivalent units and do not require machine-specific latency inputs.
4. Normalize to contiguous. Migration requires a score below 0.90. A cross-domain layout must also beat the best admitted local alternative by more than 5%. Unknown domains price every off-rank transfer as cross-domain. These thresholds favor retaining ownership near the crossover.

In the routing term, each byte carries 0.25 units within a domain and 2 units across domains. A shared domain boundary also carries a penalty of 1 unit per external byte, taken as a lower bound on the collective's score. Add 0.125 units per staged payload byte, 2²³ units once per nonidentity exchange (round trip) and 2¹⁹ per peer on the busiest rank. These coarse ratios make the crossover depend on absolute message size and document length. The external-link penalty is a conservative design assumption pending multi-domain measurements.

The two pairings are bounded searches. They can miss a better assignment requiring unequal cuts or migration of whole short documents. Within a fast domain the current search can still use the full CP communicator, with zero payload on unused edges. The heuristic has no measurements of contention, protocol changes, candidate-window launch times or independent external links within a domain.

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

## Independent B300 CP8 comparison

The eight packed shapes below were timed without Nsight after fixing the heuristic. Each value is milliseconds per warm selection forward, with nine repetitions, rotating the four modes on identical activations. The baseline uses the native fused indexer from develop through contiguous CP ownership. The best measured value per row includes all four modes.

| Document lengths (tokens) | Contiguous | Zigzag | Calibrated | Heuristic | Selected layout | Gap to best |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 24,576 | 0.393 | 0.767 | 0.395 | 0.408 | contiguous | 3.88% |
| 98,304 | 3.847 | 3.411 | 3.876 | 3.233 | rank-paired | 0.00% |
| 196,608 | 16.470 | 11.025 | 16.510 | 10.566 | rank-paired | 0.00% |
| 524,288 | 130.716 | 71.631 | 74.781 | 73.273 | rank-paired | 2.29% |
| 15 × 8,192 + 8,196 | 0.518 | 1.353 | 0.521 | 0.541 | contiguous | 4.51% |
| 3,072, 20,480, 147,456 | 10.227 | 7.437 | 10.096 | 7.302 | zigzag | 0.00% |
| 524,288, 128, 2,048, 131,072, 391,040 | 238.167 | 114.226 | 118.197 | 118.283 | zigzag | 3.55% |
| 3 × (32,768 + 65,536) | 6.162 | 6.439 | 6.193 | 6.171 | contiguous | 0.15% |

Summing the eight medians gives 219.78 ms for the heuristic and 214.03 ms for the per-case best, a 2.69% gap. The median per-case gap is 1.22% and the maximum is 4.51%. Fixed contiguous totals 406.50 ms, fixed zigzag 216.29 ms and calibrated auto 230.57 ms. The two largest packs dominate these sums. Fixed zigzag wins the aggregate by 1.61% over the heuristic when expressed as heuristic overhead relative to zigzag. Seven packs select the same layout as the fastest measured mode. At 524,288 tokens rank pairing trails zigzag by 2.29%. Repeated timings of the same layout account for some observed differences, including the largest percentage gap on the near-uniform pack.

A four-layer training check on the 196,608-token pack compared outputs, KL and seven gradients with contiguous. Warm median complete forward/backward time over three repeats was 288.22 ms contiguous, 260.70 ms zigzag and 258.46 ms rank-paired. Caller workspace rose from 512 MiB contiguous to 1,403 MiB paired. Shared scratch was reused across layers.

## Reproduction

Use `bench_selection_cp_layouts.py` with one `--lengths` list per pack. The benchmark uses shared activations and caller-owned output and scratch, warms each layout, rotates the order, synchronizes every forward, and reports the median of the per-iteration maximum over ranks. The selection measurements exclude preparation, pooling, key gather, attention and backward. If a fixed zigzag exceeds the production destination-row cap, the benchmark records the skipped mode and continues timing the feasible layouts. For example, eight four-token documents on CP8 send all 32 zigzag rows to one rank against a cap of eight. The benchmark prints preparation separately. The first preparation in a fresh process can include device initialization.

```bash
torchrun --standalone --nproc-per-node=8 benchmark/csa/bench_selection_cp_layouts.py \
    --rank-domain-ids 0 0 0 0 0 0 0 0 --lengths 98304 --lengths 196608 --repeats 9
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o selection \
    torchrun --standalone --nproc-per-node=8 benchmark/csa/bench_selection_cp_layouts.py \
    --rank-domain-ids 0 0 0 0 0 0 0 0 --lengths 32768 --lengths 262144 --nvtx
```

Pass the [cuLA B300 CP8 profile](https://github.com/inclusionAI/cuLA/blob/8ceeabdedbac76700c339a80e51b7ad9eb40cc3f/benchmarks/profiles/thd_selection_b300_cp8.json) with `--profile` to include calibrated auto. Its published absolute migration threshold is 20 ms. The benchmark preserves that setting.

## Larger process groups

Host replay used CP32 and CP64 with balanced documents, a 2,097,152-token document, a mixed 1,048,576-token pack, and 2,048 short documents. It covered one fast domain, interleaved eight-rank domains and unknown domains. With interleaved domains the long and mixed packs selected domain-local pairing in both group sizes. The balanced and short packs retained contiguous ownership. In the long-document routing test all send/receive counts matched across the virtual ranks and all moved rows stayed within their declared domain.

Across the twelve cases per group size, the median rank-0 host plan construction over five repetitions ranged from 0.17–5.05 ms for CP32 and 0.29–5.02 ms for CP64. These are host timings for preparing one rank's metadata. Cross-domain bandwidth, concurrent collective performance, GB200/B200 latency and heterogeneous per-rank compute speeds have yet to be measured. The score currently assumes equal compute throughput across the group.
