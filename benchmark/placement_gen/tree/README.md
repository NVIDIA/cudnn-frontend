# Placement tree generator

Verdict-only decision trees for `python/cudnn/sdpa/placement_table.py` (`Entry(direction="tree")`, Rule S12 in
`python/cudnn/sdpa/AGENTS.md`), for classes no single threshold orders. Today: SM100 paged d128 GQA causal prefill
(`sdpa_fwd_prefill_sm100`, cc 10.0 / 10.3). A tree answers LEAD or TRAIL only; knobs stay with their choosers.

| File | Runs on | Does |
|---|---|---|
| `cells.py` | CPU | a cell (dtype, group, h_kv, b, S_q, S_kv, page, pool order, Q layout, declaration, fill) -> declared graph facts |
| `sample.py` | CPU | draws cells the table decides (class reached by `placement_table.lookup`, unsplit, inside the per-call budget) |
| `run.py` | GPU | times the legs `auto` (default dispatch), `frost` (FROST first), `be0` / `be1` (backend plans), ABBA with the paired-clock clause |
| `fit.py` | CPU | fits one tree per class (bf16 and f16 pooled), gates, scores the holdout, `--emit`s TABLE entries |

Declarations follow FlashInfer's cuDNN prefill: `exact`, `none` (no total-Q), `bounded_wide` (its default override
cache shape) and `bounded_small` (its bounded ragged form). Bounded graphs execute with live-shape overrides.

## Refresh

Run every step in the tree the entries will land in, with cuDNN at the latest supported version. Re-run when a kernel
change touches the row's capabilities, the class key, or the split chooser.

```bash
T=benchmark/placement_gen/tree
STUDY=sm100_paged_d128_tree_20261229   # the study whose classes to refresh; a new study passes a classes JSON instead
python $T/sample.py 10.0 $STUDY train   1229 1,2,4,8 60 train.json
python $T/sample.py 10.0 $STUDY holdout 71229 7,10,12 25 holdout.json   # head counts no train cell uses
sha256sum train.json holdout.json > PREREG.sha256                       # freeze before timing
CUDA_VISIBLE_DEVICES=<idx> NVML_INDEX=<nvml idx> python $T/run.py train.json train.jsonl <shard> <nshards>
CUDA_VISIBLE_DEVICES=<idx> NVML_INDEX=<nvml idx> python $T/run.py holdout.json holdout.jsonl <shard> <nshards>
python $T/fit.py 10.0 out --train train.jsonl --holdout holdout.jsonl --skip-phase mtp --envelope --emit <new study id>
```

Time on a full-power board (record `power.limit`). Bounded cells near 2^31 query elements use 64-bit ragged offsets.
`fit.py` writes `rules.json` (its sha256 is printed) and `summary.json`. It refuses to emit unless:
- **gate**: a refit on identical input is identical, and a refit on shuffled rows with seed 1 agrees on >= 99% of the
  holdout, in every class;
- **bar**: on the holdout, non-inferior to the measured default (`auto`): regret geomean within 1%, net time >= 0,
  worst <= max(default's worst, 1.5). Changed cells are printed and not gated. `--arm` scores the same holdout timed on
  another supported backend (9.24) under the same bar.

Then freeze `rules.json` (record its sha256), draw a fresh holdout no earlier step read, time it on 9.24 and the latest
backend, and score the frozen rules on each tier: `fit.py 10.0 out --score rules.json --holdout fresh.jsonl --skip-phase mtp`.
Every tier must pass the bar above; a part that fails keeps its hand rules. `fit.py` checks that each record's class,
recomputed from the cell's facts, is the key it was recorded under, and refuses invalid timings, empty pools and an empty
`--arm`.

Paste the emitted block into `TABLE` under a comment naming the study, part, cuDNN version and cell counts, replacing the
study's previous entries for that part. The holdout is read once; on a failure, pool it into train and draw a fresh
holdout at new head counts.

## Scope

- Phases `mtp` (S_q 2-4) stay on the hand rules: a two-fit gate there agreed on only 0.94 of the holdout.
- `--envelope`: padded Q (too few study cells to fit) and groups outside the sampled 3-16 get no verdict (leaf `None`), so
  the hand rules decide them.
- Cells the D128 split chooser splits are left to it (`placement_table._packed_split`).
