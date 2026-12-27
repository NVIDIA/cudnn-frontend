# Placement table generator

`gen.py` turns a frozen FROST-vs-backend sweep into entries of `python/cudnn/sdpa/placement_table.py`, the measured table that `fwd/placement.place` and `bwd/heuristics._leads` consult before their hand-written rules (Rule S12 in `python/cudnn/sdpa/AGENTS.md`).

## Workflow

1. **Freeze a study.** Write the training grid and a seeded random holdout, record their sha256, and only then time anything. A study JSON names:
   - `id`, `row` (the FROST engine spec name), `device_cc`, `dtype` (`bf16` / `f16`);
   - `adapter`: `inference` for the generation phase of `benchmark/attention_inference`, `training` for `benchmark/attention_training`, or `recorded` when the driver stored the FE graph's own facts in each case (`case["facts"]`; e.g. a graph built by FlashInfer's cudnn path, whose declaration the case fields cannot reproduce);
   - head pair defaults (`d_qk`, `d_v`), an optional `layout` default;
   - the `train` / `holdout` JSONL paths (each one path or a list; records join on file and `idx`, so separately run supplements can be listed as they are).
   Count the holdout's on- and off-tile cells from its final lengths before timing: a transform applied after aligning S_kv (e.g. unequal per-request lengths) moves the cell off the tile.
2. **Sweep on the target part.** Run the `cudnn` (backend only), `cudnn_oss` (FROST first) and `cudnn_auto` (default dispatch) legs. Write one JSON line per (case, leg) with `ms`, `plan` and the `case` dict. Use a full-power board, and record co-tenant GPU processes at start and end. Where the backend's first plan fails to finalize, the backend-only reference is the first backend plan that builds (the default leg, when it ran a backend plan); otherwise `load` drops those cells from the fit.
   Time every kernel the call launches. Before #2519 the inference harness counted only kernels whose name *starts* with `cudnn`, which drops the backend's split-KV `void cudnn::fusion::lean_reduction_kernel<...>`. FROST's kernels were always counted. So a study timed before 2026-11-12 under-states the backend wherever it split KV (up to 1.94x on SM100 d256 decode), and its backend leg has to be re-timed before its entries are trusted. When a harness or driver changes, profile one call and list `key_averages()` before timing a grid.
3. **Fit:** `python benchmark/placement_gen/gen.py study.json`. Every case becomes graph facts, classified with `placement_table.class_key`, the same code the runtime uses. Per class, every scalar in `placement_table.FEATURES` is fit (today: `cost`, the roofline proxy; `tiles`, the parallel tiles before a KV split; `rows`, the query rows b * h_q * s_q; `kv`, the KV tokens per request; `q`, the query tokens per request). Each fit is:
   - `always`;
   - `never`;
   - or one threshold halfway between the last training loss and the first win past it, in the direction that keeps more wins.

   A threshold gives up the wins on its far side, so `always` / `never` replace it when every loss they accept is
   marginal (within twice `--margin`) and their worst training cell, then their geomean regret, is lower.

   The feature with the lowest training regret is kept and recorded in the entry. Cells within `--margin` of parity (default 3%) never move a threshold. A class that no feature can split monotonically is **NON-MONOTONE** and gets no entry; refine the class key instead.
4. **Qualify on the frozen holdout, once, at the frozen head.** The holdout must exercise every class the entries cover (on- and off-tile S_kv, every layout), was never used to fit or to choose a feature or constant, and is consumed by the run.
5. **Score.** The tool prints generated vs measured-default vs backend-only regret on train and holdout. The holdout must show no case where the generated choice is slower than the measured default beyond noise.
   A bounded declaration (`shape_overrides`, e.g. FlashInfer's ragged envelope) is classified on what it declares (layout `*_bounded`), so one entry answers every live shape under the declaration and some cells will trail the default by construction. Write its per-class bar (geomean vs the measured default, worst-cell cap) into the study record before the holdout is read, and score it on the realized shapes.
6. **Emit:** `gen.py study.json --emit` prints the entries, leaving out any entry that placement without it answers the same way on every train cell of its class (reported as "restates placement without it"). Paste them as one block under a comment naming the study, part, cuDNN version and case counts.

## Criterion-constrained fit (`--constrained`)

The margin fit above trades the worst cell for the geomean, and holdouts then fail their worst <= 1.10 (Rule S12). `--constrained` fits under the criterion directly, against the measured default leg (`cudnn_auto`, required).
- A rule's changed cells are those whose verdict differs from the default.
- A rule is feasible when its changed train cells run at geomean <= 1.0 and worst <= 1.05.
- The feasible rule with the lowest training regret wins. Ties go to fewer changed cells, then `cost`.
- No feasible rule means no entry.
- `--two-feature` also tries a second condition, `ge` on KV or query tokens, for classes no single feature orders (few query rows win over a long cache and lose over a short one). Pre-register it before timing. It emits as `Entry(..., also=(direction, threshold, feature))`; a single-feature rule wins a tie.

```
gen.py study.json --constrained [--two-feature] --rules-out RULES.json [--emit]   # fit train, freeze RULES.json
gen.py study.json --score RULES.json holdout.jsonl ...                            # score the holdout once
```

`--score` prints, per class, the changed holdout cells' geomean and worst against the default, and each twin's verdict. A twin is the class on and off the 128-key KV tile. It passes when both sides pass (geomean <= 1.0, worst <= 1.10) with at least one changed cell each. A second verdict tolerates a vacuous side: a side with no changed holdout cell keeps its existing entry, and the twin ships its passing sides if no side fails. Pre-register which verdict the study uses.

### Net-value bar (`--net`)

Rule S12 judges the fit and the holdout by net value; `--net` applies that bar to both `--constrained` and `--score`. Without it the bar above stays, so the studies fit under it reproduce.
- A rule's changed cells compare new (the engine the rule picks) with old (the default leg).
- A side passes when the changed cells' geomean new / old is <= 0.97, the time saved exceeds the time lost, and no cell is above 1.5x.
- The fit keeps the feasible rule that saves the most time. Ties go to lower training regret, then single-feature, then fewer changed cells.
- Both print saved, lost and net us, the worst ratio, the losing-cell count and the worst absolute loss.

```
gen.py study.json --constrained --net [--two-feature] --rules-out RULES.json   # fit train, freeze RULES.json
gen.py study.json --score RULES.json --net holdout.jsonl ...                  # score the holdout once
```

When a study fails on a few cells, pool its train and holdout (`train` takes a list of paths) as the next study's train, and score once on a fresh holdout at new head pairs. Where the pooled data's default leg was timed under entries that have since changed, take the backend-only leg as the default (see `sm80_paged_d256_d192_v3_20261117/pool.py`). Time on a full-power board: record `power.limit` per shard.

Entries carry the study id. Re-run the study when a kernel change touches the row's capabilities.

## Near-best test fixture

`test/python/sdpa/frost/test_placement_near_best.py` checks that the default dispatch's first leg is near the faster of the two recorded legs on `placement_cells/`: nightly rows plus cells of the studies behind table entries. `near_best_cells.py` builds it:

```
near_best_cells.py extract gb200=<run dir>,10.0,152 ... [--fp8-facts cap_*.jsonl] --out cells.json   # nightly rows -> facts + legs
near_best_cells.py verdicts cells.json --out v_<sha>.json                        # once per nightly commit, in that tree
near_best_cells.py study <study.json> ... --out study_cells.json                 # in the tree under test
near_best_cells.py freeze cells.json gb200=v_<sha>.json ... --studies study_cells.json --out frozen.json.gz
near_best_cells.py publish frozen.json.gz --out test/python/sdpa/frost/placement_cells --private private_cells.json.gz
```

FP8 / MXFP8 / FP8-KV rows take their facts from graphs captured from the harness (`--fp8-facts`: `{"key", "facts"}` lines keyed like the rows), moved to the board's device; the captures record no operands, so their Q / K / V / O get the harness layout (head-major page pool) as 16-bit rows do. `study` takes any study JSON with `train` / `holdout` lists: a study that owns table entries contributes cells around each entry's threshold, any other (a hand-rule or superseded study) a spread over its classes; adapter `bias` reads the SM90 bias study's cases. `freeze` drops a nightly row whose verdict at its own commit does not reproduce the measured default (an offline fact gap) or whose FROST plan the default would not run (unpriced). A study cell is kept only when the tree under test runs the FROST plan the study timed. The SM count is part of the facts: pass the nightly part's (GB300 152, Rubin 212 on the current boards; a wrong count shows as plans that do not reproduce). Refresh after a kernel or split change, or when a study lands: add the new study's JSON to `study`. The test reports a cell as stale when the default's first FROST plan is no longer the one its timing is for, and fails past 2% stale cells.

Every cell records `backend`, the cuDNN version its backend leg was timed on (a nightly's `gpu_info.json`, or the study JSON's required `backend` field), and `fe`, the frontend commit whose default FROST plan its FROST leg prices (the nightly's commit, or the study JSON's `fe`: the tree its FROST leg was timed on). A study JSON that does not record `fe` gets the tree `study` runs in, which only confirmed the plan, and its cells say so with `fe_timed: false`; a re-price whose timed tree is no commit (an uncommitted snapshot) is labelled the same way, with `fe` the commit that confirms its plan. The fixture's `meta.study_replay` lists every such replay tree. The test refuses a cell without them and scores each backend tier (the oldest supported, 9.24, and newer ones) as its own class. A re-price that re-times the FROST leg sets `fe` to the tree it timed; one that re-times the backend leg also sets `backend`.

`publish` writes the checked-in fixture: shapes and timings as ratios to each cell's faster leg, no suite or model names and no absolute times, for the released parts in `PUBLIC_CC`. The frozen file (model names, absolute times) and the private file (cells of any part not yet released) stay off the public tree; pass the private file to an internal run with `CUDNN_FE_PLACEMENT_CELLS=<path>`.

### Shards

The checked-in fixture is a directory of JSON-lines shards, one per board (`gb200.jsonl`, ... for nightly cells) and one per study (`<study id>.jsonl`), plus `study_replay.jsonl`. A shard's first line is its meta (a board's `cc` and `sm`; a study's `sm` and cell count), and every later line is one cell with sorted keys, in a fixed order by shape. Placement PRs that add or re-price cells of different studies or shapes therefore touch different lines and merge without conflict.

- **Add a study's cells.** Run `study` and `freeze` / `publish` as above, or edit the cells with a script that reads the fixture with `read_fixture` (in the test) and writes it with `near_best_cells.write_shards`. Commit the changed shards; never hand-edit a line.
- **Carry edits made on an older fixture.** `near_best_cells.py shard <edited fixture> --base <the fixture it was edited from> --out test/python/sdpa/frost/placement_cells` applies only the edits (cells removed, added or re-priced; board and study meta; replay commits) onto the current shards. Either side may be a shard directory or a `.json.gz` file. It refuses when a cell the edits remove or replace is no longer in the shards, which means develop changed the same cell: re-price it on the current fixture instead. A branch that still edits the old `placement_cells.json.gz` uses this after merging develop: `git show <merge base>:test/python/sdpa/frost/placement_cells.json.gz` is the base, and the branch's own gz is the edited fixture.
- `shard <fixture> --out <dir>` without `--base` rewrites the whole directory from one fixture.

### FROST-plan companion

`frost_plan_cells.json.gz` (same test file) prices the default's first FROST plan against every FROST plan a first-K study timed on the same inputs, whatever the verdict, which `placement_cells/` cannot see. Its cells are study lattices, not nightly rows, each labelled with its board, cuDNN version and timed frontend commit. `frost_plan_cells.py build <sources.json>` freezes it against the tree it runs in (each cell's `base` is that tree's regret, which the test ratchets from); `frost_plan_cells.py report` prints per-class regret on any tree.
