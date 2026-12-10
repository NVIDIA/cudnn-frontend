-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
--
-- Adapted from FlashInfer's flashinfer/batch_invariant/lean/BIKernels/Attention.lean (83cb8dac1) for the SM90
-- batch-invariant SDPA forward class of cuDNN Frontend.

/-!
# The SM90 batch-invariant SDPA forward class

The classes computed by `python/cudnn/sdpa/fwd/kernels/sm90/f16_three_wg/kernel.py` under `batch_invariant` and by
`python/cudnn/sdpa/fwd/kernels/sm100/d128_f16_single_q/kernel.py` under `BI` (`sm90Class`, `sm100Class`; the SM100 form
differs in the walk order, the lazy max in scaled units and the exp2 columns, see `tileStep`)
(`online_softmax_bi`, `bi_merge_state`, `bi_normalize`). The model is per logical row: the row's identity (its query token
and head, hence its own K and V) is the leaf index of every score and value term, so the theorems quantify over every row.
A causal row at position `p` sees the keys `[lo, p + 1)` (`lo` from the optional window); a non-causal row sees `[0, kvLen)`.
Under the SM100 class's per-row `key_mask` a key of that range is visible only if the row's keep bit is set; the tiles and
chunks the row walks stay those of the range, so they never depend on the mask's bits.

Per row and output column `d`, with `c = scale * log2(e)` and `nc = -c`:

* the score of key `k` is the opaque `score row k` (the QK `wgmma` k16 chain over the head dim, a class dimension);
* a **tile** is `T = 2^tbits` keys at an absolute multiple of `T`; its **step** on the state `(m, l, O)` takes the tile
  maximum (exact), `m' = fmax(m, mT)`, `alpha = ex2(add(mul(m, c), mul(m', nc)))`,
  `p_k = ex2(fma(s_k, c, mul(m', nc)))` (an invisible key contributes `+0`), the row sum `r` as the adjacent-pairs tree over
  the tile's keys in the order `sumOrder` (the lane layout of the reduction: `Butterfly`), `l' = fma(l, alpha, r)` and
  `O' = mul(O, alpha)` followed by one opaque `pv` step per 16 keys, ascending, on the cast probabilities;
* a **chunk** is `cpt` tiles at an absolute multiple of `cpt * T` (`cpt = 0`: the whole row is one chunk); its state is the
  step fold of its present tiles in DESCENDING order (the kernel's reverse walk) from the init `(-inf, +0, +0)`;
* the **row** is its present chunks merged in descending order from the init state (`merge`), then the epilogue
  `cvt(add(mul(O, rcp(l)), +0))` (`rcp` the correctly rounded reciprocal);
* the **Stats** member: `lse2 = add(mul(m, c), lg2(l))`, natural `mul(lse2, ln2)`;
* a **sink**: one more merge of the final `(m, l)` with a virtual key of the head's sink logit and no value.

Tile and chunk boundaries are absolute, so the term of a token depends only on its position and window (causal) or its
request's key count (non-causal), and on its row: never on the batch, the layout (dense, ragged, paged), the query length or
the placement knobs. Not modelled, and covered by bitwise GPU tests (`test/python/sdpa/frost/test_sdpa_fwd_bi.py`):
the plumbing (TMA, barriers, the P and factor hand-offs between warpgroups), the instruction semantics (`score`, `pv`,
`ex2`, `lg2`), the exact operations whose association the model fixes canonically (`fmax`; the commutativity of `add`, see
`Butterfly`), the null steps (a tile with no visible key for a row, exact up to the sign of a zero that the epilogue's
`add +0` erases) and the zero-mass finalization (a row with no visible key stores `O = +0` and Stats `-inf`, or the sink
logit in the plan's base: a select on the row's own state).
-/
namespace SdpaBI

inductive ATerm where
  | const (c : String)
  | sym (s : String)
  | score (row k : Nat)
  | kscale (row k : Nat)
  | vscale (row k : Nat)
  | add (a b : ATerm)
  | mul (a b : ATerm)
  | fma (a b c : ATerm)
  | rcp (a : ATerm)
  | fmax (a b : ATerm)
  | ex2 (a : ATerm)
  | ex2e (a : ATerm)
  | fmin (a b : ATerm)
  | safe (a : ATerm)
  | lazyMax (m cur : ATerm)
  | lg2 (a : ATerm)
  | cvt (a : ATerm)
  | nil
  | cons (head tail : ATerm)
  | pv (acc slice : ATerm) (k0 d : Nat)
  deriving DecidableEq, Repr, Inhabited

/-! ## Adjacent-pairs trees (absent leaves dropped) -/

def oComb (f : ATerm → ATerm → ATerm) : Option ATerm → Option ATerm → Option ATerm
  | none, b => b
  | some a, none => some a
  | some a, some b => some (f a b)

def pairUp (f : ATerm → ATerm → ATerm) : List (Option ATerm) → List (Option ATerm)
  | a :: b :: rest => oComb f a b :: pairUp f rest
  | l => l

/-- The tree over `2^n` leaves: `n` rounds of adjacent pairing. -/
def ptree (f : ATerm → ATerm → ATerm) : Nat → List (Option ATerm) → Option ATerm
  | 0, xs => xs.headD none
  | n+1, xs => ptree f n (pairUp f xs)

/-! ## Rows, tiles and chunks -/

/-- The fixed data of one logical row: tile `T = 2^tbits`, tiles per chunk `cpt` (0: one chunk), the row-sum leaf order
`sumOrder` (a permutation of `[0, T)`), the position `p`, the window (negative: none), the row id of the leaves, the output
column `d`, the mask mode and the request's key count. -/
structure Params where
  tbits : Nat
  cpt : Nat
  sumOrder : List Nat
  p : Nat
  win : Int
  row : Nat
  d : Nat
  causal : Bool
  kvLen : Nat
  asc : Bool
  lazy : Bool
  e2e : Bool
  th : Bool
  keep : Option Nat

def loOf (p : Nat) (win : Int) : Nat := if win < 0 then 0 else ((p : Int) - win).toNat
def loMode (causal : Bool) (p : Nat) (win : Int) : Nat := if causal then loOf p win else 0
def LMode (causal : Bool) (p kvLen : Nat) : Nat := if causal then p + 1 else kvLen

/-- What the dataflow reads of a row: the class data, its range `[lo, L)`, its keep bits and its identity. -/
structure Core where
  tbits : Nat
  cpt : Nat
  sumOrder : List Nat
  lo : Nat
  L : Nat
  row : Nat
  d : Nat
  asc : Bool
  lazy : Bool
  e2e : Bool
  th : Bool
  keep : Option Nat

def Params.lo (P : Params) : Nat := loMode P.causal P.p P.win
def Params.L (P : Params) : Nat := LMode P.causal P.p P.kvLen
def Params.core (P : Params) : Core := ⟨P.tbits, P.cpt, P.sumOrder, P.lo, P.L, P.row, P.d, P.asc, P.lazy, P.e2e, P.th, P.keep⟩

def Core.T (G : Core) : Nat := 2 ^ G.tbits

/-! The geometry over the raw fields it reads, so the row id and the output column visibly do not enter. -/

def visibleR (lo L k : Nat) : Bool := decide (lo ≤ k ∧ k < L)

/-- The row's `key_mask` keep bit of key `k` (bit `k` of the row's words); `none`: no `key_mask`, every key kept. -/
def keepR : Option Nat → Nat → Bool
  | none, _ => true
  | some w, k => w.testBit k

def tilePresentR (tbits lo L t : Nat) : Bool := (List.range (2 ^ tbits)).any (fun i => visibleR lo L (t * 2 ^ tbits + i))

def nTilesR (tbits L : Nat) : Nat := (L + 2 ^ tbits - 1) / 2 ^ tbits

def tilesOfChunkR (tbits cpt lo L j : Nat) : List Nat :=
  (if cpt = 0 then List.range (nTilesR tbits L) else (List.range cpt).map (fun i => j * cpt + i)).filter (tilePresentR tbits lo L)

def presentChunksR (tbits cpt lo L : Nat) : List Nat :=
  (List.range (if cpt = 0 then 1 else (nTilesR tbits L + cpt - 1) / cpt)).filter (fun j => !(tilesOfChunkR tbits cpt lo L j).isEmpty)

/-- A key is visible if it is in the row's range and kept; the walk (`tilesOfChunk`, `presentChunks`) reads the range only. -/
def Core.visible (G : Core) (k : Nat) : Bool := visibleR G.lo G.L k && keepR G.keep k
def Core.tilesOfChunk (G : Core) (j : Nat) : List Nat := tilesOfChunkR G.tbits G.cpt G.lo G.L j
def Core.presentChunks (G : Core) : List Nat := presentChunksR G.tbits G.cpt G.lo G.L

def Params.presentChunks (P : Params) : List Nat := P.core.presentChunks
def Params.tilesOfChunk (P : Params) (j : Nat) : List Nat := P.core.tilesOfChunk j

structure State where
  m : ATerm
  l : ATerm
  o : ATerm
  deriving DecidableEq, Repr, Inhabited

def c : ATerm := .sym "c"
def nc : ATerm := .sym "nc"
def zero : ATerm := .const "0.0"
def initState : State := ⟨.const "-inf", zero, zero⟩

def slice : List ATerm → ATerm
  | [] => .nil
  | x :: xs => .cons x (slice xs)

/-- The PV fold of one tile from `o0`: one opaque `pv` step per 16 keys, ascending, each on its 16 cast probabilities. -/
def pvFold (o0 : ATerm) (pcast : List ATerm) (k0 d : Nat) : ATerm :=
  (List.range (pcast.length / 16)).foldl (fun acc j => .pv acc (slice ((pcast.drop (16 * j)).take 16)) (k0 + 16 * j) d) o0

def neg (a : ATerm) : ATerm := .mul a (.const "-1.0")

/-- The exp2 of tile column `i`: under `e2e`, the last 4 of every 16 columns run the FMA-pipe polynomial (`ex2e`). -/
def ex2Col (e2e : Bool) (i : Nat) (a : ATerm) : ATerm := if e2e = true ∧ i % 16 ≥ 12 then .ex2e a else .ex2 a

/-- The score of visible key `k`: the opaque fold, times the key's own K scale under `th` (the per-(token, KV head)
classes: one `mul` per key, before the maximum). -/
def Core.scoreOf (G : Core) (k : Nat) : ATerm := if G.th then .mul (.score G.row k) (.kscale G.row k) else .score G.row k

/-- The PV operands of tile `t`: each column's probability cast once, under `th` first times the key's own V scale, with
`+0` for an invisible key whatever its scale. The row sum reads the probabilities, not these. -/
def Core.operands (G : Core) (t : Nat) (probs : List ATerm) : List ATerm :=
  (List.range probs.length).map (fun i =>
    let k := t * G.T + i
    .cvt (if G.th && G.visible k then .mul (probs.getD i zero) (.vscale G.row k) else probs.getD i zero))

/-- The tile step on a present tile `t`. SM90 (`online_softmax_bi`): the exact max in raw score units. SM100 (`lazy`,
`kernels/sm100/d128_f16_single_q/kernel.py` under `BI`): the max in scaled units, updated only past the rescale
threshold (`lazyMax`), with its 0-substituted form (`safe`) in the exponents. -/
def tileStep (G : Core) (st : State) (t : Nat) : State :=
  let keys := (List.range G.T).map (fun i => t * G.T + i)
  let scores : List (Option ATerm) := keys.map (fun k => if G.visible k then some (G.scoreOf k) else none)
  let mT := (ptree ATerm.fmax G.tbits scores).getD (.const "-inf")
  if G.lazy then
    let mNew := ATerm.lazyMax st.m (.mul mT c)
    let alpha := ATerm.ex2 (.fmin (.add (.safe st.m) (neg (.safe mNew))) zero)
    let probs : List ATerm :=
      (List.range G.T).map (fun i => match scores.getD i none with | some s => ex2Col G.e2e i (.fma s c (neg (.safe mNew))) | none => zero)
    let rT := (ptree ATerm.add G.tbits (G.sumOrder.map (fun i => some (probs.getD i zero)))).getD zero
    ⟨mNew, .fma st.l alpha rT, pvFold (.mul st.o alpha) (G.operands t probs) (t * G.T) G.d⟩
  else
    let mNew := ATerm.fmax st.m mT
    let alpha := ATerm.ex2 (.add (.mul st.m c) (.mul mNew nc))
    let nms := ATerm.mul mNew nc
    let probs : List ATerm := scores.map (fun s => match s with | some s => .ex2 (.fma s c nms) | none => zero)
    let rT := (ptree ATerm.add G.tbits (G.sumOrder.map (fun i => some (probs.getD i zero)))).getD zero
    ⟨mNew, .fma st.l alpha rT, pvFold (.mul st.o alpha) (G.operands t probs) (t * G.T) G.d⟩

/-- `bi_merge_state` / `bi_merge_output`: the running state `a` with the finished chunk `b`. -/
def merge (a b : State) : State :=
  let m := ATerm.fmax a.m b.m
  let nms := ATerm.mul m nc
  let a1 := ATerm.ex2 (.add (.mul a.m c) nms)
  let a2 := ATerm.ex2 (.add (.mul b.m c) nms)
  ⟨m, .fma b.l a2 (.mul a.l a1), .fma b.o a2 (.mul a.o a1)⟩

/-- The merge with the max in scaled units (`kernel._bi_merge`, `bi_fixup` folding ascending). -/
def mergeScaled (a b : State) : State :=
  let m := ATerm.fmax a.m b.m
  let a1 := ATerm.ex2 (.add a.m (neg m))
  let a2 := ATerm.ex2 (.add b.m (neg m))
  ⟨m, .fma b.l a2 (.mul a.l a1), .fma b.o a2 (.mul a.o a1)⟩

def Core.merge (G : Core) : State → State → State := if G.lazy then mergeScaled else SdpaBI.merge

/-- The walk order of tiles in a chunk and of chunks in a row: SM90 descending, SM100 ascending. -/
def Core.order (G : Core) (xs : List Nat) : List Nat := if G.asc then xs else xs.reverse

/-- A chunk: its present tiles in the walk order from the init state. -/
def chunkState (G : Core) (j : Nat) : State := (G.order (G.tilesOfChunk j)).foldl (tileStep G) initState

/-- The fused row: its present chunks merged in the walk order from the init state. -/
def fused (G : Core) : State := (G.order G.presentChunks).foldl (fun acc j => G.merge acc (chunkState G j)) initState

def epilogue (st : State) : ATerm := .cvt (.add (.mul st.o (.rcp st.l)) zero)

def output (P : Params) : ATerm := epilogue (fused P.core)

/-! ## Stats and sinks (`bi_normalize`) -/

def ln2 : ATerm := .const "ln2"
def log2e : ATerm := .const "log2e"
def sink : ATerm := .sym "sink"

/-- The final max in scaled units: SM90 stores raw scores (`mul(m, c)`), the SM100 class scaled ones. -/
def scaledMax (lazy : Bool) (m : ATerm) : ATerm := if lazy then m else .mul m c

def lse2Of (lazy : Bool) (st : State) : ATerm := .add (scaledMax lazy st.m) (.lg2 st.l)
def lseEOf (lazy : Bool) (st : State) : ATerm := .mul (lse2Of lazy st) ln2

def lse2 (P : Params) : ATerm := lse2Of P.lazy (fused P.core)
def lseE (P : Params) : ATerm := lseEOf P.lazy (fused P.core)

/-- The sink merge of a final state: `t = fmax(mul(m, c), s2)`, `a = ex2(ms - t)`, `l' = fma(l, a, ex2(s2 - t))`. -/
structure SinkState where
  top : ATerm
  a : ATerm
  l : ATerm
  o : ATerm
  deriving DecidableEq, Repr

def sinkMerge (lazy : Bool) (st : State) : SinkState :=
  let ms := scaledMax lazy st.m
  let s2 := ATerm.mul sink log2e
  let top := ATerm.fmax ms s2
  let a := ATerm.ex2 (.add ms (.mul top (.const "-1.0")))
  ⟨top, a, .fma st.l a (.ex2 (.add s2 (.mul top (.const "-1.0")))), st.o⟩

def epilogueSink (s : SinkState) : ATerm := .cvt (.add (.mul s.o (.mul s.a (.rcp s.l))) zero)
def lse2SinkOf (s : SinkState) : ATerm := .add s.top (.lg2 s.l)

def outputSink (P : Params) : ATerm := epilogueSink (sinkMerge P.lazy (fused P.core))
def lse2Sink (P : Params) : ATerm := lse2SinkOf (sinkMerge P.lazy (fused P.core))

/-! ## The visible range: mask mode and position only -/

theorem causal_output_ignores_kvLen (P : Params) (h : P.causal = true) (k : Nat) :
    output { P with kvLen := k } = output P := by
  simp [output, Params.core, Params.L, Params.lo, LMode, loMode, h]

theorem noncausal_output_ignores_position (P : Params) (h : P.causal = false) (p : Nat) (win : Int) :
    output { P with p := p, win := win } = output P := by
  simp [output, Params.core, Params.L, Params.lo, LMode, loMode, h]

/-- The present chunks and tiles of a row are functions of `(causal, p, win, kvLen, T, cpt)` only: the batch, the layout
and the plan do not appear. -/
theorem boundaries_absolute (P Q : Params) (hp : P.p = Q.p) (hw : P.win = Q.win) (hT : P.tbits = Q.tbits)
    (hC : P.cpt = Q.cpt) (hm : P.causal = Q.causal) (hk : P.kvLen = Q.kvLen) :
    P.presentChunks = Q.presentChunks := by
  simp only [Params.presentChunks, Params.core, Params.lo, Params.L, Core.presentChunks, hp, hw, hT, hC, hm, hk]

theorem tiles_absolute (P Q : Params) (j : Nat) (hp : P.p = Q.p) (hw : P.win = Q.win) (hT : P.tbits = Q.tbits)
    (hC : P.cpt = Q.cpt) (hm : P.causal = Q.causal) (hk : P.kvLen = Q.kvLen) :
    P.tilesOfChunk j = Q.tilesOfChunk j := by
  simp only [Params.tilesOfChunk, Params.core, Params.lo, Params.L, Core.tilesOfChunk, hp, hw, hT, hC, hm, hk]

/-- **The walk ignores `key_mask`**: a row's present chunks and the tiles of each are those of its range, whatever its keep
bits; the bits reach only the visibility of each key inside the walked tiles. -/
theorem walk_ignores_keep (P : Params) (keep : Option Nat) :
    { P with keep := keep }.presentChunks = P.presentChunks ∧
      ∀ j, { P with keep := keep }.tilesOfChunk j = P.tilesOfChunk j :=
  ⟨rfl, fun _ => rfl⟩

/-- Without `key_mask` the visible keys are the range. -/
theorem visible_no_keep (G : Core) (h : G.keep = none) (k : Nat) : G.visible k = visibleR G.lo G.L k := by
  simp [Core.visible, h, keepR]

/-- **A `key_mask` that keeps the row's whole range is no mask**: the fused state, and so output, Stats and the sink
terms, equal the unmasked row's. -/
theorem fused_keep_all (G : Core) (w : Nat) (h : ∀ k, visibleR G.lo G.L k = true → w.testBit k = true) :
    fused { G with keep := some w } = fused { G with keep := none } := by
  have hv : Core.visible { G with keep := some w } = Core.visible { G with keep := none } := by
    funext k
    cases hr : visibleR G.lo G.L k
    · simp [Core.visible, hr]
    · simp [Core.visible, keepR, hr, h k hr]
  have hs : tileStep { G with keep := some w } = tileStep { G with keep := none } := by
    funext st t
    unfold tileStep Core.scoreOf Core.operands
    rw [hv]
    rfl
  unfold fused chunkState
  rw [hs]
  rfl

theorem keep_all_terms (P : Params) (w : Nat) (h : ∀ k, visibleR P.lo P.L k = true → w.testBit k = true) :
    output { P with keep := some w } = output { P with keep := none } ∧
      lse2 { P with keep := some w } = lse2 { P with keep := none } ∧
      outputSink { P with keep := some w } = outputSink { P with keep := none } ∧
      lse2Sink { P with keep := some w } = lse2Sink { P with keep := none } := by
  have hf : fused { P with keep := some w }.core = fused { P with keep := none }.core := fused_keep_all P.core w h
  simp only [output, lse2, outputSink, lse2Sink, hf, and_self]

/-! ## The split placement: one chunk per CTA, an index-addressed workspace, the ordered fixup -/

/-- Slot `j` of the workspace holds chunk `j`'s state, whatever CTA `σ` computed it on. -/
def workspace (P : Params) (_σ : Nat → Nat) (j : Nat) : State := chunkState P.core j

/-- The fixup merges the present slots in the fused walk order from the init state. -/
def fixup (G : Core) (ws : Nat → State) (js : List Nat) : State := (G.order js).foldl (fun acc j => G.merge acc (ws j)) initState

def splitKernel (P : Params) (σ : Nat → Nat) : ATerm := epilogue (fixup P.core (workspace P σ) P.presentChunks)

/-- **The split placement computes the fused class** for every assignment of chunks to CTAs. -/
theorem splitKernel_eq_fused (P : Params) (σ : Nat → Nat) : splitKernel P σ = output P := rfl

/-- The merge is not associative as a dataflow, so a CTA holds exactly one chunk or all of them: a unit covering a proper
prefix of chunks, merged with a later state, computes a different term. -/
theorem merge_not_assoc :
    let a : State := ⟨.sym "ma", .sym "la", .sym "oa"⟩
    let b : State := ⟨.sym "mb", .sym "lb", .sym "ob"⟩
    let d : State := ⟨.sym "md", .sym "ld", .sym "od"⟩
    merge (merge a b) d ≠ merge a (merge b d) := by decide

theorem mergeScaled_not_assoc :
    let a : State := ⟨.sym "ma", .sym "la", .sym "oa"⟩
    let b : State := ⟨.sym "mb", .sym "lb", .sym "ob"⟩
    let d : State := ⟨.sym "md", .sym "ld", .sym "od"⟩
    mergeScaled (mergeScaled a b) d ≠ mergeScaled a (mergeScaled b d) := by decide

/-! ## The launch model -/

/-- A row of a launch: the token's absolute position, its request's key count, its head, its row id and its `key_mask`
keep bits (`none` without `key_mask`). -/
structure Row where
  p : Nat
  kvLen : Nat
  h : Nat
  row : Nat
  keep : Option Nat := none
  deriving DecidableEq, Repr

/-- The class data of a launch: tile bits, tiles per chunk, the row-sum order, the window, the mask mode, the walk
order, the max-update form and the exp2 form. -/
structure Class where
  tbits : Nat
  cpt : Nat
  sumOrder : List Nat
  win : Int
  causal : Bool
  asc : Bool
  lazy : Bool
  e2e : Bool
  th : Bool

def Class.params (K : Class) (d : Nat) (r : Row) : Params :=
  ⟨K.tbits, K.cpt, K.sumOrder, r.p, K.win, r.row, d, K.causal, r.kvLen, K.asc, K.lazy, K.e2e, K.th, r.keep⟩

def rowOutput (K : Class) (d : Nat) (r : Row) : ATerm := output (K.params d r)
def rowLse (K : Class) (r : Row) : ATerm := lse2 (K.params 0 r)
def rowOutputSink (K : Class) (d : Nat) (r : Row) : ATerm := outputSink (K.params d r)
def rowLseSink (K : Class) (r : Row) : ATerm := lse2Sink (K.params 0 r)

/-- Row `i` of a segment whose query tokens end at key `kv_len` (bottom-right causal): position `kv_len - q_len + i`.
A full prefill, a chunked prefill and a multi-token decode step are all segments. -/
def segmentRow (kv_len q_len i h row : Nat) (keep : Option Nat := none) : Row := ⟨kv_len - q_len + i, kv_len, h, row, keep⟩

/-- A decode step for a request with `kv_len` keys: the token at position `kv_len - 1`. -/
def decodeRow (kv_len h row : Nat) (keep : Option Nat := none) : Row := ⟨kv_len - 1, kv_len, h, row, keep⟩

/-- **Prefill == decode, causal class.** Row `i` of any segment and the decode step at the same position have the same
term, so a full prefill, a chunked prefill, a multi-token decode and a decode step agree; dense, ragged and paged K/V hand
the kernel the same keys at the same positions, so they are the same rows of this model. -/
theorem prefill_decode_agree (K : Class) (hc : K.causal = true) (d kv_len q_len i h row : Nat) (keep : Option Nat) :
    rowOutput K d (segmentRow kv_len q_len i h row keep) = rowOutput K d (decodeRow (kv_len - q_len + i + 1) h row keep) := by
  simp [rowOutput, Class.params, segmentRow, decodeRow, output, Params.core, Params.L, Params.lo, LMode, loMode, hc]

theorem lse_prefill_decode_agree (K : Class) (hc : K.causal = true) (kv_len q_len i h row : Nat) (keep : Option Nat) :
    rowLse K (segmentRow kv_len q_len i h row keep) = rowLse K (decodeRow (kv_len - q_len + i + 1) h row keep) := by
  simp [rowLse, Class.params, segmentRow, decodeRow, lse2, Params.core, Params.L, Params.lo, LMode, loMode, hc]

theorem sink_prefill_decode_agree (K : Class) (hc : K.causal = true) (d kv_len q_len i h row : Nat) (keep : Option Nat) :
    rowOutputSink K d (segmentRow kv_len q_len i h row keep) = rowOutputSink K d (decodeRow (kv_len - q_len + i + 1) h row keep) ∧
    rowLseSink K (segmentRow kv_len q_len i h row keep) = rowLseSink K (decodeRow (kv_len - q_len + i + 1) h row keep) := by
  constructor <;>
    simp [rowOutputSink, rowLseSink, Class.params, segmentRow, decodeRow, outputSink, lse2Sink, Params.core, Params.L,
      Params.lo, LMode, loMode, hc]

/-- **Prefill == multi-token decode, non-causal class**: every token of a request has its request's term, whichever
segment it sits in. -/
theorem prefill_decode_agree_noncausal (K : Class) (hc : K.causal = false) (d kv_len q_len q_len' i j h row : Nat)
    (keep : Option Nat) : rowOutput K d (segmentRow kv_len q_len i h row keep) = rowOutput K d (segmentRow kv_len q_len' j h row keep) := by
  simp [rowOutput, Class.params, segmentRow, output, Params.core, Params.L, Params.lo, LMode, loMode, hc]

/-- The launch applies the per-row term to every row; there is no batch parameter inside. -/
def launch (K : Class) (d M : Nat) (rows : Fin M → Row) (r : Fin M) : ATerm := rowOutput K d (rows r)

theorem determinism (K : Class) (d M : Nat) (rows : Fin M → Row) (r : Fin M) : launch K d M rows r = launch K d M rows r :=
  rfl

/-- **Batch invariance**: equal rows give equal outputs whatever the batch size, position or neighbours. -/
theorem batch_invariance (K : Class) (d : Nat) {M₁ M₂ : Nat} (rows₁ : Fin M₁ → Row) (rows₂ : Fin M₂ → Row) (r₁ : Fin M₁)
    (r₂ : Fin M₂) (h : rows₁ r₁ = rows₂ r₂) : launch K d M₁ rows₁ r₁ = launch K d M₂ rows₂ r₂ := by
  simp only [launch, h]

theorem permutation_invariance (K : Class) (d : Nat) {M : Nat} (rows : Fin M → Row) (σ : Fin M → Fin M) (r : Fin M) :
    launch K d M (rows ∘ σ) r = launch K d M rows (σ r) := rfl

theorem subbatch_invariance (K : Class) (d : Nat) {M k : Nat} (rows : Fin M → Row) (sel : Fin k → Fin M) (i : Fin k) :
    launch K d k (rows ∘ sel) i = launch K d M rows (sel i) := rfl

theorem lse_batch_invariance (K : Class) {M₁ M₂ : Nat} (rows₁ : Fin M₁ → Row) (rows₂ : Fin M₂ → Row) (r₁ : Fin M₁)
    (r₂ : Fin M₂) (h : rows₁ r₁ = rows₂ r₂) : rowLse K (rows₁ r₁) = rowLse K (rows₂ r₂) := by
  rw [h]

/-! ## The placement space

The BI plans vary the scheduler order, PackGQA and (with the split placement) the fused or one-chunk-per-CTA unit. None of
them reaches a row's term: the order assigns rows to CTAs, PackGQA groups rows of one KV head into a tile without any
reduction across rows, and the unit kind picks the fused fold or the split kernel, which `splitKernel_eq_fused` equates. -/

structure Config where
  sched : Nat
  pack : Bool
  split : Bool
  deriving DecidableEq, Repr

def kernel (b : Config) (P : Params) (σ : Nat → Nat) : ATerm := if b.split then splitKernel P σ else output P

theorem kernel_eq_output (b : Config) (P : Params) (σ : Nat → Nat) : kernel b P σ = output P := by
  unfold kernel
  split <;> rfl

/-- **Configuration invariance**: every plan of the class computes the class term. -/
theorem config_invariance (b₁ b₂ : Config) (P : Params) (σ τ : Nat → Nat) : kernel b₁ P σ = kernel b₂ P τ := by
  rw [kernel_eq_output, kernel_eq_output]

/-! ## The SM90 instance -/

/-- The row-sum leaf order of the SM90 64-key tile: lane `q` of a quad owns keys `8j + 2q + e`; its 16 keys are summed as
the adjacent-pairs tree in slot order (`e` fastest, then `j`), and the quad's four lane sums then pair as `(0,1),(2,3)` and
the two pairs (`Butterfly`). That is the adjacent-pairs tree over the keys in this order. -/
def sm90SumOrder : List Nat :=
  (List.range 64).map (fun s => 8 * ((s / 2) % 8) + 2 * (s / 16) + s % 2)

/-- The classes `three_wg` computes: 64-key tiles, 8 tiles per 512-key chunk up to a 256-column head tile, and one chunk
per row for the D512/D576 storage. -/
def sm90Class (headTile : Nat) (win : Int) (causal : Bool) : Class :=
  ⟨6, if headTile ≤ 256 then 8 else 0, sm90SumOrder, win, causal, false, false, false, false⟩

theorem sm90SumOrder_perm : sm90SumOrder.length = 64 ∧ sm90SumOrder.Nodup ∧ ∀ k ∈ sm90SumOrder, k < 64 := by
  native_decide

/-! ## The SM100 / SM103 instance -/

def bitrev5 (j : Nat) : Nat := 16 * (j % 2) + 8 * (j / 2 % 2) + 4 * (j / 4 % 2) + 2 * (j / 8 % 2) + j / 16 % 2

/-- The row-sum leaf order of the SM100 128-key tile (`pointwise.row_sum_sigma`): per 32-key block, keys `k` and `k + 16`
first, then `+8`, `+4`, `+2`, `+1` (a warp butterfly over keys with xor masks 16..1), then the blocks pairwise. That is the
adjacent-pairs tree over each block's keys in bit-reversed order, blocks ascending. -/
def sm100SumOrder : List Nat :=
  (List.range 128).map (fun s => 32 * (s / 32) + bitrev5 (s % 32))

/-- The classes the single-Q body computes under `BI`: 128-key tiles, 4 tiles per 512-key chunk, ascending, the lazy
max, `ex2` on every column (the FMA-pipe columns, `e2e`, are off on SM100 / SM103). -/
def sm100Class (win : Int) (causal : Bool) : Class :=
  ⟨7, 4, sm100SumOrder, win, causal, true, true, false, false⟩

/-- The per-(token, KV head) scale classes on the same body (FP8 K / V with FP32 `descale_k` / `descale_v` per key). -/
def sm100ThClass (win : Int) (causal : Bool) : Class :=
  ⟨7, 4, sm100SumOrder, win, causal, true, true, false, true⟩

/-- The SM100 class at D256: the D64 / D128 class, 4-tile (512-key) chunks included. -/
def sm100D256Class (win : Int) (causal : Bool) : Class :=
  sm100Class win causal

theorem sm100SumOrder_perm : sm100SumOrder.length = 128 ∧ sm100SumOrder.Nodup ∧ ∀ k ∈ sm100SumOrder, k < 128 := by
  native_decide

end SdpaBI
