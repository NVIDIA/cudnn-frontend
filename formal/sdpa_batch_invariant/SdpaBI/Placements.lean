-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
import SdpaBI.Attention
import SdpaBI.Butterfly

/-!
# The SM100 / SM103 placements compute the class

Each placement below computes `sm100Class` (D64 / D128) or `sm100D256Class` (D256) per row, up to `TermEquiv`: the
commutativity of `add`, and the commutativity, associativity and `-inf` identity of `fmax`. Here `fmax` is the maximum
under the total order of non-NaN fp32 values with `-0 < +0` (masked keys score `-inf`; NaN scores are outside the
contract). That is what the ftz `FMNMX` leaf reductions, `cute.arch.fmax` and swap-AB's `red.shared.max.s32` on
order-preserving keys compute, bit for bit; `add` is IEEE round-to-nearest, commutative bit for bit.
Under ftz the `-inf` identity needs normalized inputs: `FMNMX.FTZ` flushes a denormal operand to a signed zero, so
`fmax(-inf, d)` is not `d` for a denormal `d`.

* **Quadrant** (`kernels/sm100/d128_f16_single_q/kernel.py` under `BI_QUAD`, D64 decode): warp `w` owns keys
  `[32w, 32w + 32)` of each 128-key tile; the row max is the max of the four block maxima; the row sum is
  `(S0 + S1) + (S2 + S3)` over the sigma block sums.
* **Swap-AB** (`kernels/sm100/d256_f16_swap_ab/kernel.py` under `BI`, decode at D64 / D128 / D256, up to 16 live
  query rows, one per column): per column, the max is a 32-lane butterfly per warp, then `red.shared.max` across the
  group's four warps in any arrival order; the row sum is the per-warp butterfly over a 32-key block, then the four
  blocks as the quadrant combines them.
* **Lookahead CTA pair** (`kernels/sm100/d256_f16_lookahead/`, D256): the single-Q tile step; absolute chunks fold from
  the init state and merge, in order, into a per-SM merged-O workspace slot.

The theorems quantify over the row, its `key_mask` keep bits included (`Row.keep`), so they cover every placement
that serves `key_mask`. The steps read the class's per-key K / V scales (`Core.scoreOf`, `Core.operands`), though no placement here
serves low-bit K/V (it runs on the single-Q body). Pages of 1, 2 or 4 keys change only how K and V reach shared memory
(the gather stage), not the keys or their positions, so they are the same rows of the model.

Not modelled, and covered by the bitwise GPU tests (`test/python/sdpa/frost/test_sdpa_fwd_bi.py`): the bare
compare-and-select max (`cute.math.max` without `ftz`) with which the single-Q body and the quadrant combine their leaf
maxima. It returns its second operand on a tie, so the sign of a zero tile maximum can differ between the two partitions
(two 64-key leaves, four 32-key blocks); that sign reaches only `ex2(±0) = 1` and an `add` with `lg2(l) > 0`. The
`cta_group::2` MMA of the lookahead pair rounds as `cta_group::1` does (instruction semantics).
-/
namespace SdpaBI

def negInf : ATerm := .const "-inf"

/-! ## Equivalence of terms -/

/-- Equality up to the commutativity of `add` and the commutativity, associativity and `-inf` identity of `fmax`,
closed under every constructor. -/
inductive TermEquiv : ATerm → ATerm → Prop
  | refl (a : ATerm) : TermEquiv a a
  | symm {a b : ATerm} : TermEquiv a b → TermEquiv b a
  | trans {a b d : ATerm} : TermEquiv a b → TermEquiv b d → TermEquiv a d
  | addComm (a b : ATerm) : TermEquiv (.add a b) (.add b a)
  | maxComm (a b : ATerm) : TermEquiv (.fmax a b) (.fmax b a)
  | maxAssoc (a b d : ATerm) : TermEquiv (.fmax (.fmax a b) d) (.fmax a (.fmax b d))
  | maxNegInf (a : ATerm) : TermEquiv (.fmax negInf a) a
  | add {a a' b b' : ATerm} : TermEquiv a a' → TermEquiv b b' → TermEquiv (.add a b) (.add a' b')
  | mul {a a' b b' : ATerm} : TermEquiv a a' → TermEquiv b b' → TermEquiv (.mul a b) (.mul a' b')
  | fmax {a a' b b' : ATerm} : TermEquiv a a' → TermEquiv b b' → TermEquiv (.fmax a b) (.fmax a' b')
  | fmin {a a' b b' : ATerm} : TermEquiv a a' → TermEquiv b b' → TermEquiv (.fmin a b) (.fmin a' b')
  | lazyMax {a a' b b' : ATerm} : TermEquiv a a' → TermEquiv b b' → TermEquiv (.lazyMax a b) (.lazyMax a' b')
  | cons {a a' b b' : ATerm} : TermEquiv a a' → TermEquiv b b' → TermEquiv (.cons a b) (.cons a' b')
  | fma {a a' b b' e e' : ATerm} : TermEquiv a a' → TermEquiv b b' → TermEquiv e e' → TermEquiv (.fma a b e) (.fma a' b' e')
  | rcp {a a' : ATerm} : TermEquiv a a' → TermEquiv (.rcp a) (.rcp a')
  | ex2 {a a' : ATerm} : TermEquiv a a' → TermEquiv (.ex2 a) (.ex2 a')
  | ex2e {a a' : ATerm} : TermEquiv a a' → TermEquiv (.ex2e a) (.ex2e a')
  | safe {a a' : ATerm} : TermEquiv a a' → TermEquiv (.safe a) (.safe a')
  | lg2 {a a' : ATerm} : TermEquiv a a' → TermEquiv (.lg2 a) (.lg2 a')
  | cvt {a a' : ATerm} : TermEquiv a a' → TermEquiv (.cvt a) (.cvt a')
  | pv {a a' b b' : ATerm} (k0 d : Nat) : TermEquiv a a' → TermEquiv b b' → TermEquiv (.pv a b k0 d) (.pv a' b' k0 d)

theorem TermEquiv.of_addEquiv {a b : ATerm} (h : AddEquiv a b) : TermEquiv a b := by
  induction h with
  | refl a => exact .refl a
  | comm a b => exact .addComm a b
  | congr _ _ iha ihb => exact .add iha ihb
  | trans _ _ iha ihb => exact .trans iha ihb

/-! ## The max of a list of terms -/

/-- `fmax(x0, fmax(x1, ... fmax(xn, -inf)))`. -/
def foldMax : List ATerm → ATerm
  | [] => negInf
  | x :: xs => .fmax x (foldMax xs)

theorem foldMax_append (xs ys : List ATerm) : TermEquiv (.fmax (foldMax xs) (foldMax ys)) (foldMax (xs ++ ys)) := by
  induction xs with
  | nil => exact .maxNegInf _
  | cons x xs ih => exact .trans (.maxAssoc _ _ _) (.fmax (.refl x) ih)

theorem foldMax_perm {xs ys : List ATerm} (h : xs.Perm ys) : TermEquiv (foldMax xs) (foldMax ys) := by
  induction h with
  | nil => exact .refl _
  | cons x _ ih => exact .fmax (.refl x) ih
  | swap x y l =>
    -- fmax y (fmax x r) ~ fmax x (fmax y r)
    exact .trans (.symm (.maxAssoc _ _ _)) (.trans (.fmax (.maxComm y x) (.refl _)) (.maxAssoc _ _ _))
  | trans _ _ ih1 ih2 => exact .trans ih1 ih2

theorem foldMax_single (x : ATerm) : TermEquiv (foldMax [x]) x :=
  .trans (.maxComm _ _) (.maxNegInf x)

/-! ## Reduction shapes -/

/-- The shape of a reduction tree over leaf indices. -/
inductive Shape where
  | leaf (i : Nat)
  | node (a b : Shape)
  deriving DecidableEq, Repr, Inhabited

def Shape.leaves : Shape → List Nat
  | .leaf i => [i]
  | .node a b => a.leaves ++ b.leaves

def Shape.eval (f : ATerm → ATerm → ATerm) (s : Nat → ATerm) : Shape → ATerm
  | .leaf i => s i
  | .node a b => f (a.eval f s) (b.eval f s)

def Shape.shift (k : Nat) : Shape → Shape
  | .leaf i => .leaf (k + i)
  | .node a b => .node (a.shift k) (b.shift k)

theorem Shape.eval_shift (f : ATerm → ATerm → ATerm) (s : Nat → ATerm) (k : Nat) (t : Shape) :
    (t.shift k).eval f s = t.eval f (fun i => s (k + i)) := by
  induction t with
  | leaf i => rfl
  | node a b iha ihb => simp only [Shape.shift, Shape.eval, iha, ihb]

theorem Shape.eval_congr (f : ATerm → ATerm → ATerm) (hf : ∀ {a a' b b'}, TermEquiv a a' → TermEquiv b b' → TermEquiv (f a b) (f a' b'))
    {s s' : Nat → ATerm} (t : Shape) (h : ∀ i ∈ t.leaves, TermEquiv (s i) (s' i)) : TermEquiv (t.eval f s) (t.eval f s') := by
  induction t with
  | leaf i => exact h i (by simp [Shape.leaves])
  | node a b iha ihb =>
    exact hf (iha fun i hi => h i (by simp [Shape.leaves, hi])) (ihb fun i hi => h i (by simp [Shape.leaves, hi]))

/-- The max over a shape whose masked leaves read `-inf`. -/
def Shape.evalMax (vis : Nat → Bool) (s : Nat → ATerm) : Shape → ATerm
  | .leaf i => if vis i then s i else negInf
  | .node a b => .fmax (a.evalMax vis s) (b.evalMax vis s)

theorem Shape.evalMax_flat (vis : Nat → Bool) (s : Nat → ATerm) (t : Shape) :
    TermEquiv (t.evalMax vis s) (foldMax ((t.leaves.filter vis).map s)) := by
  induction t with
  | leaf i =>
    by_cases h : vis i = true
    · simp only [Shape.evalMax, Shape.leaves, h, if_true, List.filter, List.map]
      exact .symm (foldMax_single _)
    · have h' : vis i = false := by simpa using h
      simp only [Shape.evalMax, Shape.leaves, h', List.filter, List.map]
      exact .refl _
  | node a b iha ihb =>
    simp only [Shape.evalMax, Shape.leaves, List.filter_append, List.map_append]
    exact .trans (.fmax iha ihb) (foldMax_append _ _)

/-- Two max shapes over permuted leaves compute equivalent terms. -/
theorem Shape.evalMax_perm (vis : Nat → Bool) (s : Nat → ATerm) {t u : Shape} (h : t.leaves.Perm u.leaves) :
    TermEquiv (t.evalMax vis s) (u.evalMax vis s) :=
  .trans (t.evalMax_flat vis s) (.trans (foldMax_perm ((h.filter vis).map s)) (.symm (u.evalMax_flat vis s)))

/-! ## The adjacent-pairs tree as a shape -/

def pairUpS : List Shape → List Shape
  | a :: b :: rest => .node a b :: pairUpS rest
  | l => l

def ptreeS : Nat → List Shape → Option Shape
  | 0, xs => xs.head?
  | n+1, xs => ptreeS n (pairUpS xs)

theorem pairUp_shapes (f : ATerm → ATerm → ATerm) (s : Nat → ATerm) (xs : List Shape) :
    pairUp f (xs.map (fun t => some (t.eval f s))) = (pairUpS xs).map (fun t => some (t.eval f s)) := by
  induction xs using pairUpS.induct with
  | case1 a b rest ih => simp only [List.map, pairUp, pairUpS, oComb, Shape.eval, ih]
  | case2 l h =>
    match l, h with
    | [], _ => rfl
    | [_], _ => rfl
    | a :: b :: rest, h => exact absurd rfl (h a b rest)

theorem ptree_shapes (f : ATerm → ATerm → ATerm) (s : Nat → ATerm) (n : Nat) (xs : List Shape) :
    ptree f n (xs.map (fun t => some (t.eval f s))) = (ptreeS n xs).map (fun t => t.eval f s) := by
  induction n generalizing xs with
  | zero => cases xs <;> rfl
  | succ n ih => simp only [ptree, ptreeS, pairUp_shapes, ih]

theorem length_pairUp (f : ATerm → ATerm → ATerm) (xs : List (Option ATerm)) : (pairUp f xs).length = (xs.length + 1) / 2 := by
  induction xs using pairUp.induct f with
  | case1 a b rest ih => simp only [pairUp, List.length_cons, ih]; omega
  | case2 l h =>
    match l, h with
    | [], _ => rfl
    | [_], _ => simp [pairUp]
    | a :: b :: rest, h => exact absurd rfl (h a b rest)

theorem foldMax_pairUp (xs : List (Option ATerm)) :
    TermEquiv (foldMax ((pairUp ATerm.fmax xs).filterMap id)) (foldMax (xs.filterMap id)) := by
  induction xs using pairUp.induct ATerm.fmax with
  | case1 a b rest ih =>
    cases a <;> cases b <;> simp only [pairUp, oComb, List.filterMap_cons, id, foldMax]
    · exact ih
    · exact .fmax (.refl _) ih
    · exact .fmax (.refl _) ih
    · exact .trans (.maxAssoc _ _ _) (.fmax (.refl _) (.fmax (.refl _) ih))
  | case2 l h =>
    match l, h with
    | [], _ => exact .refl _
    | [_], _ => exact .refl _
    | a :: b :: rest, h => exact absurd rfl (h a b rest)

/-- The model's max tree (absent leaves dropped) is the max of its present leaves. -/
theorem ptree_max (n : Nat) (xs : List (Option ATerm)) (h : xs.length ≤ 2 ^ n) :
    TermEquiv ((ptree ATerm.fmax n xs).getD negInf) (foldMax (xs.filterMap id)) := by
  induction n generalizing xs with
  | zero =>
    match xs, h with
    | [], _ => exact .refl _
    | [none], _ => exact .refl _
    | [some x], _ => exact .symm (foldMax_single x)
  | succ n ih =>
    have hl : (pairUp ATerm.fmax xs).length ≤ 2 ^ n := by rw [length_pairUp]; rw [Nat.pow_succ] at h; omega
    exact .trans (ih _ hl) (foldMax_pairUp xs)

theorem filterMap_ite (l : List Nat) (p : Nat → Bool) (g : Nat → ATerm) :
    (l.map (fun i => if p i then some (g i) else none)).filterMap id = (l.filter p).map g := by
  induction l with
  | nil => rfl
  | cons i l ih => by_cases h : p i = true <;> simp [List.filter, h, ih]

/-! ## Commuted add trees -/

def Shape.minLeaf : Shape → Nat
  | .leaf i => i
  | .node a b => min a.minLeaf b.minLeaf

/-- Children ordered by their least leaf. -/
def Shape.canon : Shape → Shape
  | .leaf i => .leaf i
  | .node a b => if a.canon.minLeaf ≤ b.canon.minLeaf then .node a.canon b.canon else .node b.canon a.canon

theorem Shape.eval_canon (s : Nat → ATerm) (t : Shape) : TermEquiv (t.eval .add s) (t.canon.eval .add s) := by
  induction t with
  | leaf i => exact .refl _
  | node a b iha ihb =>
    simp only [Shape.canon]
    split
    · exact .add iha ihb
    · exact .trans (.add iha ihb) (.addComm _ _)

theorem Shape.eval_of_canon (s : Nat → ATerm) {t u : Shape} (h : t.canon = u.canon) : TermEquiv (t.eval .add s) (u.eval .add s) :=
  .trans (t.eval_canon s) (h ▸ .symm (u.eval_canon s))

/-! ## The SM100 tile's trees -/

/-- The sigma tree of one 32-key block: the adjacent-pairs tree over the keys in bit-reversed order. -/
def sigmaBlock : Shape := (ptreeS 5 ((List.range 32).map (fun s => .leaf (bitrev5 s)))).getD default

/-- The class's 128-key row-sum tree, cut at its 32-key blocks: `(S0 + S1) + (S2 + S3)`. -/
def sigmaTile : Shape :=
  .node (.node (sigmaBlock.shift 0) (sigmaBlock.shift 32)) (.node (sigmaBlock.shift 64) (sigmaBlock.shift 96))

set_option maxRecDepth 100000 in
theorem ptreeS_sm100SumOrder : ptreeS 7 (sm100SumOrder.map .leaf) = some sigmaTile := by decide

/-- Lane `l` of a warp after the butterfly rounds with lane offsets 16, 8, 4, 2, 1 (own value first). -/
def bfly : Nat → Nat → Shape
  | 0, l => .leaf l
  | r+1, l => .node (bfly r l) (bfly r (l ^^^ (16 >>> r)))

set_option maxRecDepth 100000 in
/-- Every lane's butterfly is the sigma block tree up to the commutativity of `add`. -/
theorem bfly_canon : ∀ l : Fin 32, (bfly 5 l.val).canon = sigmaBlock.canon := by decide

/-! ## Congruence through the tile step, the fold, the merge and the epilogues -/

def StateEquiv (a b : State) : Prop := TermEquiv a.m b.m ∧ TermEquiv a.l b.l ∧ TermEquiv a.o b.o

theorem StateEquiv.refl (a : State) : StateEquiv a a := ⟨.refl _, .refl _, .refl _⟩

theorem neg_congr {a a' : ATerm} (h : TermEquiv a a') : TermEquiv (neg a) (neg a') := .mul h (.refl _)

theorem getD_map_congr {h h' : Nat → ATerm} (hh : ∀ i, TermEquiv (h i) (h' i)) (L : List Nat) (i : Nat) :
    TermEquiv ((L.map h).getD i zero) ((L.map h').getD i zero) := by
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map]
  cases L[i]? with
  | none => exact .refl _
  | some j => exact hh j

theorem slice_congr {h h' : Nat → ATerm} (hh : ∀ i, TermEquiv (h i) (h' i)) (L : List Nat) :
    TermEquiv (slice (L.map h)) (slice (L.map h')) := by
  induction L with
  | nil => exact .refl _
  | cons i L ih => exact .cons (hh i) ih

theorem pvFold_congr {o0 o0' : ATerm} (ho : TermEquiv o0 o0') {h h' : Nat → ATerm} (hh : ∀ i, TermEquiv (h i) (h' i))
    (L : List Nat) (k0 d : Nat) : TermEquiv (pvFold o0 (L.map h) k0 d) (pvFold o0' (L.map h') k0 d) := by
  unfold pvFold
  simp only [List.length_map, ← List.map_drop, ← List.map_take]
  generalize List.range (L.length / 16) = js
  induction js generalizing o0 o0' with
  | nil => exact ho
  | cons j js ih => exact ih (.pv _ _ ho (slice_congr hh _))

/-- The PV operand of tile column `i` from its probability `p` (`Core.operands`, column by column). -/
def Core.operand (G : Core) (t i : Nat) (p : ATerm) : ATerm :=
  .cvt (if G.th && G.visible (t * G.T + i) then .mul p (.vscale G.row (t * G.T + i)) else p)

theorem operands_range (G : Core) (t n : Nat) (f : Nat → ATerm) :
    G.operands t ((List.range n).map f) = (List.range n).map (fun i => G.operand t i (f i)) := by
  unfold Core.operands Core.operand
  rw [List.length_map, List.length_range]
  apply List.map_congr_left
  intro i hi
  simp [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (List.mem_range.mp hi)]

theorem operand_congr (G : Core) (t i : Nat) {p p' : ATerm} (h : TermEquiv p p') : TermEquiv (G.operand t i p) (G.operand t i p') := by
  unfold Core.operand
  split
  · exact .cvt (.mul h (.refl _))
  · exact .cvt h

/-- The scores of tile `t` (absent: invisible key). -/
def tileScores (G : Core) (t : Nat) : List (Option ATerm) :=
  ((List.range G.T).map (fun i => t * G.T + i)).map (fun k => if G.visible k then some (G.scoreOf k) else none)

def tileProb (G : Core) (t : Nat) (mNew : ATerm) (i : Nat) : ATerm :=
  match (tileScores G t).getD i none with
  | some s => ex2Col G.e2e i (.fma s c (neg (.safe mNew)))
  | none => zero

/-- The class's lazy tile step with the tile max `mT` and the row sum `rT` (of the probabilities by tile column)
supplied by the placement. -/
def lazyStep (mT : ATerm) (rT : (Nat → ATerm) → ATerm) (G : Core) (st : State) (t : Nat) : State :=
  let mNew := ATerm.lazyMax st.m (.mul mT c)
  let alpha := ATerm.ex2 (.fmin (.add (.safe st.m) (neg (.safe mNew))) zero)
  let probs := (List.range G.T).map (tileProb G t mNew)
  ⟨mNew, .fma st.l alpha (rT (fun i => probs.getD i zero)), pvFold (.mul st.o alpha) (G.operands t probs) (t * G.T) G.d⟩

def classMax (G : Core) (t : Nat) : ATerm := (ptree ATerm.fmax G.tbits (tileScores G t)).getD negInf
def classSum (G : Core) (P : Nat → ATerm) : ATerm := (ptree ATerm.add G.tbits (G.sumOrder.map (fun i => some (P i)))).getD zero

theorem tileStep_lazy (G : Core) (hl : G.lazy = true) (st : State) (t : Nat) :
    tileStep G st t = lazyStep (classMax G t) (classSum G) G st t := by
  unfold tileStep lazyStep classMax classSum tileProb tileScores
  simp only [hl, if_true]
  rfl

theorem lazyStep_congr (G : Core) (t : Nat) {mT mT' : ATerm} (hm : TermEquiv mT mT') {rT rT' : (Nat → ATerm) → ATerm}
    (hr : ∀ P P', (∀ i, TermEquiv (P i) (P' i)) → TermEquiv (rT P) (rT' P')) {st st' : State} (hst : StateEquiv st st') :
    StateEquiv (lazyStep mT rT G st t) (lazyStep mT' rT' G st' t) := by
  have hmNew : TermEquiv (.lazyMax st.m (.mul mT c)) (.lazyMax st'.m (.mul mT' c)) := .lazyMax hst.1 (.mul hm (.refl _))
  have halpha := TermEquiv.ex2 (.fmin (.add (.safe hst.1) (neg_congr (.safe hmNew))) (.refl zero))
  have hp : ∀ i, TermEquiv (tileProb G t (.lazyMax st.m (.mul mT c)) i) (tileProb G t (.lazyMax st'.m (.mul mT' c)) i) := by
    intro i
    unfold tileProb
    generalize (tileScores G t).getD i none = o
    cases o with
    | none => exact .refl _
    | some s =>
      have h := TermEquiv.fma (.refl s) (.refl c) (neg_congr (.safe hmNew))
      dsimp only
      unfold ex2Col
      by_cases hc : (G.e2e = true ∧ i % 16 ≥ 12)
      · rw [if_pos hc, if_pos hc]; exact .ex2e h
      · rw [if_neg hc, if_neg hc]; exact .ex2 h
  dsimp only [lazyStep]
  refine ⟨hmNew, .fma hst.2.1 halpha (hr _ _ (getD_map_congr hp _)), ?_⟩
  rw [operands_range, operands_range]
  exact pvFold_congr (.mul hst.2.2 halpha) (fun i => operand_congr G t i (hp i)) _ _ _

theorem merge_congr {a a' b b' : State} (ha : StateEquiv a a') (hb : StateEquiv b b') : StateEquiv (merge a b) (merge a' b') := by
  have hm := TermEquiv.fmax ha.1 hb.1
  have hn := TermEquiv.mul hm (.refl nc)
  have h1 := TermEquiv.ex2 (.add (.mul ha.1 (.refl c)) hn)
  have h2 := TermEquiv.ex2 (.add (.mul hb.1 (.refl c)) hn)
  exact ⟨hm, .fma hb.2.1 h2 (.mul ha.2.1 h1), .fma hb.2.2 h2 (.mul ha.2.2 h1)⟩

theorem mergeScaled_congr {a a' b b' : State} (ha : StateEquiv a a') (hb : StateEquiv b b') :
    StateEquiv (mergeScaled a b) (mergeScaled a' b') := by
  have hm := TermEquiv.fmax ha.1 hb.1
  have h1 := TermEquiv.ex2 (.add ha.1 (neg_congr hm))
  have h2 := TermEquiv.ex2 (.add hb.1 (neg_congr hm))
  exact ⟨hm, .fma hb.2.1 h2 (.mul ha.2.1 h1), .fma hb.2.2 h2 (.mul ha.2.2 h1)⟩

theorem Core.merge_congr (G : Core) {a a' b b' : State} (ha : StateEquiv a a') (hb : StateEquiv b b') :
    StateEquiv (G.merge a b) (G.merge a' b') := by
  unfold Core.merge
  split
  · exact mergeScaled_congr ha hb
  · exact SdpaBI.merge_congr ha hb

theorem foldl_congr {f g : State → Nat → State} (h : ∀ st st' t, StateEquiv st st' → StateEquiv (f st t) (g st' t))
    (xs : List Nat) {a a' : State} (ha : StateEquiv a a') : StateEquiv (xs.foldl f a) (xs.foldl g a') := by
  induction xs generalizing a a' with
  | nil => exact ha
  | cons x xs ih => exact ih (h _ _ _ ha)

/-- The fused row of a placement whose tile step is `step`. -/
def fusedWith (step : Core → State → Nat → State) (G : Core) : State :=
  (G.order G.presentChunks).foldl (fun acc j => G.merge acc ((G.order (G.tilesOfChunk j)).foldl (step G) initState)) initState

theorem fused_eq_fusedWith (G : Core) : fused G = fusedWith tileStep G := rfl

theorem fusedWith_congr {step step' : Core → State → Nat → State} (G : Core)
    (h : ∀ st st' t, StateEquiv st st' → StateEquiv (step G st t) (step' G st' t)) :
    StateEquiv (fusedWith step G) (fusedWith step' G) := by
  unfold fusedWith
  exact foldl_congr (fun _ _ j ha => G.merge_congr ha (foldl_congr h (G.order (G.tilesOfChunk j)) (.refl _))) _ (.refl _)

theorem epilogue_congr {a b : State} (h : StateEquiv a b) : TermEquiv (epilogue a) (epilogue b) :=
  .cvt (.add (.mul h.2.2 (.rcp h.2.1)) (.refl _))

theorem scaledMax_congr (lazy : Bool) {m m' : ATerm} (h : TermEquiv m m') : TermEquiv (scaledMax lazy m) (scaledMax lazy m') := by
  unfold scaledMax
  split
  · exact h
  · exact .mul h (.refl _)

theorem lse2Of_congr (lazy : Bool) {a b : State} (h : StateEquiv a b) : TermEquiv (lse2Of lazy a) (lse2Of lazy b) :=
  .add (scaledMax_congr lazy h.1) (.lg2 h.2.1)

theorem sinkMerge_congr (lazy : Bool) {a b : State} (h : StateEquiv a b) :
    let x := sinkMerge lazy a; let y := sinkMerge lazy b
    TermEquiv x.top y.top ∧ TermEquiv x.a y.a ∧ TermEquiv x.l y.l ∧ TermEquiv x.o y.o := by
  have hms := scaledMax_congr lazy h.1
  have ht := TermEquiv.fmax hms (.refl (.mul sink log2e))
  have ha := TermEquiv.ex2 (.add hms (.mul ht (.refl (.const "-1.0"))))
  exact ⟨ht, ha, .fma h.2.1 ha (.ex2 (.add (.refl _) (.mul ht (.refl (.const "-1.0"))))), h.2.2⟩

/-- A placement's four stored terms: output, base-2 Stats, and the two with a sink. -/
def outputWith (step : Core → State → Nat → State) (P : Params) : ATerm := epilogue (fusedWith step P.core)
def lse2With (step : Core → State → Nat → State) (P : Params) : ATerm := lse2Of P.lazy (fusedWith step P.core)
def outputSinkWith (step : Core → State → Nat → State) (P : Params) : ATerm := epilogueSink (sinkMerge P.lazy (fusedWith step P.core))
def lse2SinkWith (step : Core → State → Nat → State) (P : Params) : ATerm := lse2SinkOf (sinkMerge P.lazy (fusedWith step P.core))

/-- A placement whose tile step is equivalent to the class's stores equivalent output, Stats, and sink terms. -/
theorem placement_terms (step : Core → State → Nat → State) (P : Params)
    (h : ∀ st st' t, StateEquiv st st' → StateEquiv (step P.core st t) (tileStep P.core st' t)) :
    TermEquiv (outputWith step P) (output P) ∧ TermEquiv (lse2With step P) (lse2 P) ∧
      TermEquiv (outputSinkWith step P) (outputSink P) ∧ TermEquiv (lse2SinkWith step P) (lse2Sink P) := by
  have hf := fusedWith_congr P.core h
  rw [← fused_eq_fusedWith] at hf
  have hs := sinkMerge_congr P.lazy hf
  exact ⟨epilogue_congr hf, lse2Of_congr _ hf,
    .cvt (.add (.mul hs.2.2.2 (.mul hs.2.1 (.rcp hs.2.2.1))) (.refl _)), .add hs.1 (.lg2 hs.2.2.1)⟩

/-! ## The placements' tile steps -/

/-- The row sum over a 128-key tile as four 32-key block trees `blk`, combined `(S0 + S1) + (S2 + S3)`. -/
def tileSum (blk : Shape) (P : Nat → ATerm) : ATerm :=
  .add (.add (blk.eval .add P) (blk.eval .add (fun i => P (32 + i))))
    (.add (blk.eval .add (fun i => P (64 + i))) (blk.eval .add (fun i => P (96 + i))))

/-- A placement's tile step: the max over the reduction shape `mx` (masked keys read `-inf`), the row sum over the
block tree `blk`, and the class step around them. -/
def placeStep (mx blk : Shape) (G : Core) (st : State) (t : Nat) : State :=
  lazyStep (mx.evalMax (fun i => G.visible (t * G.T + i)) (fun i => G.scoreOf (t * G.T + i))) (tileSum blk) G st t

/-- `row_max_reduction` (`frost/tile_dsl/pointwise.py`): rounds of groups of three, each folded left. -/
def group3 : List Shape → List Shape
  | a :: b :: d :: rest => .node (.node a b) d :: group3 rest
  | [a, b] => [.node a b]
  | l => l

def rowMaxReduction : Nat → List Shape → Shape
  | 0, xs => xs.headD default
  | n+1, xs => match xs with
    | [x] => x
    | _ => rowMaxReduction n (group3 xs)

/-- The quadrant's tile max: warp `w`'s `row_max_reduction` over keys `[32w, 32w + 32)`, then the four block maxima as
`max(max(B0, B1), max(B2, B3))`. -/
def quadMax : Shape :=
  let blockMax (w : Nat) : Shape := rowMaxReduction 5 ((List.range 32).map (fun i => .leaf (32 * w + i)))
  .node (.node (blockMax 0) (blockMax 1)) (.node (blockMax 2) (blockMax 3))

/-- The quadrant placement's tile step. -/
def quadrantStep : Core → State → Nat → State := placeStep quadMax sigmaBlock

/-- Swap-AB's tile max for column lane `l`: each warp's 32-lane butterfly, then the four warp maxima in one arrival order
of `red.shared.max` (`swapAB_computes_class` takes every order). -/
def swapMax (l : Nat) : Shape :=
  .node (.node ((bfly 5 l).shift 0) ((bfly 5 l).shift 32)) (.node ((bfly 5 l).shift 64) ((bfly 5 l).shift 96))

/-- The swap-AB placement's tile step for the column read from lane `l`, with the max reduced by `mx`. -/
def swapStep (mx : Shape) (l : Nat) : Core → State → Nat → State := placeStep mx (bfly 5 l)

set_option maxRecDepth 100000 in
theorem quadMax_leaves : quadMax.leaves = List.range 128 := by decide

set_option maxRecDepth 100000 in
theorem swapMax_leaves : ∀ l : Fin 32, ((swapMax l.val).leaves.isPerm (List.range 128)) = true := by decide

/-! ## Each placement step is the class step -/

theorem classSum_sm100 (G : Core) (hT : G.tbits = 7) (hs : G.sumOrder = sm100SumOrder) (P : Nat → ATerm) :
    classSum G P = tileSum sigmaBlock P := by
  have hmap : sm100SumOrder.map (fun i => some (P i)) = (sm100SumOrder.map Shape.leaf).map (fun t => some (t.eval .add P)) := by
    rw [List.map_map]; rfl
  unfold classSum
  rw [hT, hs, hmap, ptree_shapes, ptreeS_sm100SumOrder]
  simp only [Option.map_some', Option.getD_some, sigmaTile, Shape.eval, Shape.eval_shift, Nat.zero_add, tileSum]

theorem tileSum_congr (blk : Shape) {P P' : Nat → ATerm} (h : ∀ i, TermEquiv (P i) (P' i)) :
    TermEquiv (tileSum blk P) (tileSum blk P') := by
  have e := fun (k : Nat) => blk.eval_congr .add (fun ha hb => .add ha hb) (s := fun i => P (k + i)) (s' := fun i => P' (k + i))
    (fun i _ => h (k + i))
  have e0 := blk.eval_congr .add (fun ha hb => .add ha hb) (s := P) (s' := P') (fun i _ => h i)
  exact .add (.add e0 (e 32)) (.add (e 64) (e 96))

theorem tileSum_bfly (l : Fin 32) (P : Nat → ATerm) : TermEquiv (tileSum (bfly 5 l.val) P) (tileSum sigmaBlock P) := by
  have e := fun (s : Nat → ATerm) => Shape.eval_of_canon s (bfly_canon l)
  exact .add (.add (e _) (e _)) (.add (e _) (e _))

theorem classMax_flat (G : Core) (hT : G.tbits = 7) (t : Nat) :
    TermEquiv (classMax G t)
      (foldMax (((List.range 128).filter (fun i => G.visible (t * G.T + i))).map (fun i => G.scoreOf (t * G.T + i)))) := by
  have h128 : G.T = 128 := by simp [Core.T, hT]
  have hs : tileScores G t = (List.range 128).map (fun i => if G.visible (t * G.T + i) then some (G.scoreOf (t * G.T + i)) else none) := by
    unfold tileScores; rw [h128, List.map_map]; rfl
  unfold classMax
  have hl : (tileScores G t).length ≤ 2 ^ G.tbits := by rw [hs, hT]; simp
  refine .trans (ptree_max _ _ hl) ?_
  rw [hs, filterMap_ite]
  exact .refl _

theorem placeStep_equiv (mx blk : Shape) (hmx : mx.leaves.Perm (List.range 128))
    (hblk : ∀ P, TermEquiv (tileSum blk P) (tileSum sigmaBlock P))
    (G : Core) (hT : G.tbits = 7) (hs : G.sumOrder = sm100SumOrder) (hl : G.lazy = true) :
    ∀ st st' t, StateEquiv st st' → StateEquiv (placeStep mx blk G st t) (tileStep G st' t) := by
  intro st st' t hst
  rw [tileStep_lazy G hl]
  have hmax : TermEquiv (mx.evalMax (fun i => G.visible (t * G.T + i)) (fun i => G.scoreOf (t * G.T + i))) (classMax G t) :=
    .trans (mx.evalMax_flat _ _) (.trans (foldMax_perm ((hmx.filter _).map _)) (.symm (classMax_flat G hT t)))
  refine lazyStep_congr G t hmax (fun P P' hP => ?_) hst
  rw [classSum_sm100 G hT hs]
  exact .trans (tileSum_congr blk hP) (hblk P')

/-! ## The placements compute the class -/

/-- The four stored terms of a row (output and Stats, without and with a sink) of a placement whose step agrees with the
class step on every SM100 class core. -/
def ComputesClass (step : Core → State → Nat → State) (K : Class) : Prop :=
  ∀ (d : Nat) (r : Row),
    TermEquiv (outputWith step (K.params d r)) (rowOutput K d r) ∧ TermEquiv (lse2With step (K.params 0 r)) (rowLse K r) ∧
      TermEquiv (outputSinkWith step (K.params d r)) (rowOutputSink K d r) ∧
      TermEquiv (lse2SinkWith step (K.params 0 r)) (rowLseSink K r)

theorem computesClass_of_step (step : Core → State → Nat → State) (K : Class) (hT : K.tbits = 7)
    (hs : K.sumOrder = sm100SumOrder) (hl : K.lazy = true)
    (h : ∀ G : Core, G.tbits = 7 → G.sumOrder = sm100SumOrder → G.lazy = true →
      ∀ st st' t, StateEquiv st st' → StateEquiv (step G st t) (tileStep G st' t)) : ComputesClass step K := by
  intro d r
  have hd := placement_terms step (K.params d r) (h _ hT hs hl)
  have h0 := placement_terms step (K.params 0 r) (h _ hT hs hl)
  exact ⟨hd.1, h0.2.1, hd.2.2.1, h0.2.2.2⟩

/-- **The quadrant placement** (D64 decode) computes the SM100 class. -/
theorem quadrant_computes_class (win : Int) (causal : Bool) : ComputesClass quadrantStep (sm100Class win causal) :=
  computesClass_of_step _ _ rfl rfl rfl fun G hT hs hl =>
    placeStep_equiv quadMax sigmaBlock (quadMax_leaves ▸ List.Perm.refl _) (fun _ => .refl _) G hT hs hl

/-- **The swap-AB placement** (decode, D64 / D128 on `sm100Class`, D256 on `sm100D256Class`) computes the class, for
every column lane `l` and every max reduction over the tile's keys (each arrival order of `red.shared.max`). -/
theorem swapAB_computes_class (mx : Shape) (hmx : mx.leaves.Perm (List.range 128)) (l : Fin 32) (win : Int) (causal : Bool) :
    ComputesClass (swapStep mx l.val) (sm100Class win causal) ∧ ComputesClass (swapStep mx l.val) (sm100D256Class win causal) :=
  ⟨computesClass_of_step _ _ rfl rfl rfl fun G hT hs hl => placeStep_equiv mx _ hmx (tileSum_bfly l) G hT hs hl,
   computesClass_of_step _ _ rfl rfl rfl fun G hT hs hl => placeStep_equiv mx _ hmx (tileSum_bfly l) G hT hs hl⟩

/-- Swap-AB's own max shape (one arrival order) satisfies the hypothesis of `swapAB_computes_class`. -/
theorem swapMax_perm (l : Fin 32) : (swapMax l.val).leaves.Perm (List.range 128) := List.isPerm_iff.mp (swapMax_leaves l)

/-- The lookahead pair's row: the single-Q tile step; each absolute chunk from the init state, merged in order into the
per-SM workspace slot. -/
def lookaheadRow (P : Params) : State :=
  (P.core.order P.presentChunks).foldl (fun ws j => P.core.merge ws (chunkState P.core j)) initState

/-- **The lookahead pair** (D256) computes `sm100D256Class`: the workspace fold is the fused fold. -/
theorem lookahead_computes_class (win : Int) (causal : Bool) (d : Nat) (r : Row) :
    epilogue (lookaheadRow ((sm100D256Class win causal).params d r)) = rowOutput (sm100D256Class win causal) d r := rfl

/-- **Across placements:** a D256 row stored by swap-AB decode and by the lookahead pair are equivalent terms. -/
theorem swapAB_lookahead_agree (l : Fin 32) (win : Int) (causal : Bool) (d : Nat) (r : Row) :
    TermEquiv (outputWith (swapStep (swapMax l.val) l.val) ((sm100D256Class win causal).params d r))
      (epilogue (lookaheadRow ((sm100D256Class win causal).params d r))) := by
  rw [lookahead_computes_class]
  exact ((swapAB_computes_class _ (swapMax_perm l) l win causal).2 d r).1

end SdpaBI
