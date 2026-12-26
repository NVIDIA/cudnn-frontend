-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import BIKernels.GEMM
import BIGemm.Schedule

/-!
# The batch-invariant GEMM kernels: every placement computes its class

Scope: batch invariance, not correctness. The theorems say an output element is a function of its row, its column and
the plan's class (`Schedule.classOf`, which takes no `M`); they say nothing about how close that function is to the
exact product. Correctness is the GPU tests' job (`test_matmul_determinism.py`, `test_quantized_matmul.py`).

The per-element dataflow uses the opaque K-step terms of `BIKernels.GEMM` (`GTerm`): one constructor per MMA
instruction, a leaf `(row, step, column)` for the operand slices, `add` / `mul` / `fma` for the correctly rounded fp32
operations. Equality is syntactic: no commutativity or associativity is assumed anywhere, so two placements are equal
here only if they issue the same operations on the same operands in the same order.

What the source does and where:
* mainloop: each chunk of a tile is a fold from `+0` over its k-tiles ascending, `kt / mmaK` steps per k-tile, ascending
  (`_quantized/mainloop.py:40-49`, `_quantized/blockscaled.py:746-753`); the first step runs without the accumulator
  input, modelled as the step on `+0` (the two can differ only in the sign of an all-zero result, the same on every
  placement);
* chunk folds: the workspace fixup (`_fixup.py:41-43`), the in-CTA running sum in TMEM (`_quantized/epilogue.py:105-139`,
  `234-280`), and the in-cluster mailbox fold with a per-subtile owner (`_quantized/epilogue.py:469-526`);
* the block-scale fp8 promotion, grouped or per block (`_quantized/blockscale_fp8.py:448-535`);
* the epilogue chain, in the kernel and in the fixup (`_quantized/arithmetic.py:100-115`, `_quantized/kernel.py:367`,
  `_fixup.py:31-48`);
* SM90 bf16: a register accumulator filled with `+0`, every wgmma accumulating, k-tiles ascending
  (`_sm90/dense_gemm.py:648-649, 666-719`), the workspace fixup when split or biased (`_sm90/launch.py:42, 85`).

Not modelled, and covered by the GPU tests instead (`test_batch_invariant_cluster_fold_matches_workspace_and_cta_fold`,
`test_quantized_cluster_split_matches_workspace`, the rows-and-replays tests): that tile shape, cluster shape, 2-CTA
pairing, B-reuse, raster, swizzle and the swapped decode records leave each element's step sequence and operand slices
unchanged. Those knobs choose which CTA computes an element; the per-element term has no slot for them.

Also not modelled: the SM90 per-tensor FP8 path (`promote`, `_sm90/dense_gemm.py:652-664`), where each 128-element
K tile's wgmma chain starts from `+0` and one `add.rn` folds it into the accumulator, k-tiles ascending.
-/
namespace BIGemm

open BIK.GEMM

/-- The opaque K-step of each instruction format. `e4m3_bs` folds `mma32` steps inside its 128-element blocks. -/
def stepOf : Fmt → KStep
  | .bf16 => GTerm.mma16
  | .tf32 => GTerm.mma8tf32
  | .e4m3 => GTerm.mma32
  | .e5m2 => GTerm.mma32
  | .mxfp8 => GTerm.mma32mx
  | .mxfp8_k64 => GTerm.mma64mx8
  | .nvfp4 => GTerm.mma64bs
  | .nvfp4_sm120 => GTerm.mma64bs_sm120
  | .nvfp4_k128 => GTerm.mma128bs
  | .mxfp4 => GTerm.mma64mx
  | .mxfp4_k128 => GTerm.mma128mx4
  | .mxfp4w8a => GTerm.mma32mxw48
  | .mxfp4w8a_k64 => GTerm.mma64mxw48
  | .e4m3_bs => GTerm.mma32

/-! ## The mainloop: k-tiles ascending, steps ascending inside a k-tile -/

theorem foldStepsG_add (step : KStep) (a : RowData) (b : ColData) (acc : GTerm) (t0 m n : Nat) :
    foldStepsG step a b acc t0 (m + n) = foldStepsG step a b (foldStepsG step a b acc t0 m) (t0 + m) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    show foldStepsG step a b acc t0 (m + n + 1) = _
    simp [foldStepsG, ih, Nat.add_assoc]

/-- `n` k-tiles of `inner` steps each, from step `t0`: the `for k_tile` / `for j` loops of `mma_fold`. -/
def ktileFold (step : KStep) (a : RowData) (b : ColData) (inner : Nat) (acc : GTerm) (t0 : Nat) : Nat → GTerm
  | 0 => acc
  | n + 1 => foldStepsG step a b (ktileFold step a b inner acc t0 n) (t0 + n * inner) inner

theorem ktileFold_eq (step : KStep) (a : RowData) (b : ColData) (inner : Nat) (acc : GTerm) (t0 n : Nat) :
    ktileFold step a b inner acc t0 n = foldStepsG step a b acc t0 (n * inner) := by
  induction n with
  | zero => simp [ktileFold, foldStepsG]
  | succ n ih => rw [ktileFold, ih, ← foldStepsG_add, Nat.succ_mul]

/-- Chunk `c` of a tile: a fold from `+0` over its `nkt` k-tiles (`mma_fold` is entered once per chunk and turns the
accumulator input off on that chunk's first step). Chunk `c`'s steps follow chunk `c - 1`'s in the step numbering. -/
def chunkFold (step : KStep) (a : RowData) (b : ColData) (inner nkt c : Nat) : GTerm :=
  ktileFold step a b inner .zero (c * (nkt * inner)) nkt

theorem chunkFold_eq (step : KStep) (a : RowData) (b : ColData) (inner nkt c : Nat) :
    chunkFold step a b inner nkt c = chunkPartialG step a b (nkt * inner) c := by
  simp [chunkFold, chunkPartialG, ktileFold_eq]

/-- **The k-tile is not in the term**: two k-tiles that run the same number of steps per chunk give the same chunk
partial. The plan check (`PlanOK`) requires every admitted k-tile to run the class's padded step count. -/
theorem chunkFold_ktile_free (step : KStep) (a : RowData) (b : ColData) (i₁ n₁ i₂ n₂ c : Nat) (h : n₁ * i₁ = n₂ * i₂) :
    chunkFold step a b i₁ n₁ c = chunkFold step a b i₂ n₂ c := by
  rw [chunkFold_eq, chunkFold_eq, h]

/-! ## The three chunk folds

`BIK.GEMM.fixup P C` is the workspace fixup: `acc = +0; for c in 0 .. C-1: acc = add.rn(acc, P_c)` (`_fixup.py:41-43`). -/

/-- The in-CTA running sum after chunks `0 .. n`: `sum = add(+0, P_0)` (`epilogue.py:134`), then `sum = add(sum, P_c)`
(`epilogue.py:138`). -/
def ctaRunning (P : Nat → GTerm) : Nat → GTerm
  | 0 => .add .zero (P 0)
  | n + 1 => .add (ctaRunning P n) (P (n + 1))

/-- The in-CTA chunk fold of `C` chunks: passes `c = 0 .. C-2` build the running sum and the last pass writes
`acc = add(sum, P_{C-1})` (`epilogue.py:129`, `234-280`). At `C = 1` the last pass would read a running sum no pass wrote
(`stale`): `can_implement` admits the record only for split classes (`_knobs.py:239`). -/
def ctaFold (stale : GTerm) (P : Nat → GTerm) : Nat → GTerm
  | 0 => stale
  | 1 => .add stale (P 0)
  | n + 2 => .add (ctaRunning P n) (P (n + 1))

theorem ctaRunning_eq_fixup (P : Nat → GTerm) (n : Nat) : ctaRunning P n = fixup P (n + 1) := by
  induction n with
  | zero => rfl
  | succ n ih => simp [ctaRunning, fixup, ih]

theorem ctaFold_eq_fixup (stale : GTerm) (P : Nat → GTerm) (C : Nat) (h : 2 ≤ C) : ctaFold stale P C = fixup P C := by
  match C, h with
  | n + 2, _ => simp [ctaFold, fixup, ctaRunning_eq_fixup]

/-- Why the `chunks == 1` guard matters: with one chunk the in-CTA record would fold a stale running sum. -/
theorem ctaFold_one_ne_fixup (P : Nat → GTerm) : ctaFold (.sym "stale") P 1 ≠ fixup P 1 := by
  simp [ctaFold, fixup]

/-- The mailbox slot peer `r` writes for owner `o` (`epilogue.py:475`). -/
def sendSlot (C o r : Nat) : Nat := r - (r + (C - 1 - o)) / C

/-- The mailbox slot the owner `o` reads for chunk `c ≠ o` (`epilogue.py:521`). -/
def readSlot (o c : Nat) : Nat := c - (if o < c then 1 else 0)

/-- **Writers and reader agree on every slot**, for every cluster size and owner. -/
theorem sendSlot_eq_readSlot (C o r : Nat) (ho : o < C) (hr : r < C) : sendSlot C o r = readSlot o r := by
  unfold sendSlot readSlot
  by_cases h : o < r
  · have hC : 0 < C := by omega
    have hge : C ≤ r + (C - 1 - o) := by omega
    have hq : (r + (C - 1 - o)) / C = 1 := by
      rw [Nat.div_eq_sub_div hC hge, Nat.div_eq_of_lt (by omega)]
    simp [h, hq]
  · have hq : (r + (C - 1 - o)) / C = 0 := Nat.div_eq_of_lt (by omega)
    simp [h, hq]

/-- The `C - 1` peers write `C - 1` distinct slots below `C - 1`: no fragment overwrites another. -/
theorem readSlot_injective (o r r' : Nat) (h₁ : r ≠ o) (h₂ : r' ≠ o) (h : readSlot o r = readSlot o r') : r = r' := by
  unfold readSlot at h
  split at h <;> split at h <;> omega

theorem readSlot_lt (C o r : Nat) (ho : o < C) (hr : r < C) (h : r ≠ o) : readSlot o r < C - 1 := by
  unfold readSlot; split <;> omega

/-- The mailbox after the peers' `st.async` stores, in rank order (`epilogue.py:473-486`; the slots are distinct, so the
order is immaterial). Slots nobody writes are never read. -/
def sends (C o : Nat) (P : Nat → GTerm) : Nat → Nat → GTerm
  | 0 => fun _ => .zero
  | r + 1 => if r = o then sends C o P r else fun s => if s = sendSlot C o r then P r else sends C o P r s

theorem sends_spec (C o : Nat) (P : Nat → GTerm) (ho : o < C) :
    ∀ n r, n ≤ C → r < n → r ≠ o → sends C o P n (sendSlot C o r) = P r := by
  intro n
  induction n with
  | zero => intro r _ hr; omega
  | succ n ih =>
    intro r hn hr hro
    by_cases hno : n = o
    · rw [sends, if_pos hno]
      exact ih r (by omega) (by omega) hro
    · rw [sends, if_neg hno]
      by_cases hrn : r = n
      · subst hrn; simp
      · have hne : sendSlot C o r ≠ sendSlot C o n := by
          rw [sendSlot_eq_readSlot C o r ho (by omega), sendSlot_eq_readSlot C o n ho (by omega)]
          intro h; exact hrn (readSlot_injective o r n hro hno h)
        simp only [hne, if_false]
        exact ih r (by omega) (by omega) hro

/-- The owner's fold: `acc = +0`, then chunk order, its own partial at `c = o`, the mailbox slot of rank `c` elsewhere
(`epilogue.py:515-526`). -/
def clusterFoldN (o : Nat) (own : GTerm) (mb : Nat → GTerm) : Nat → GTerm
  | 0 => .zero
  | n + 1 => .add (clusterFoldN o own mb n) (if n = o then own else mb (readSlot o n))

def clusterFold (C o : Nat) (P : Nat → GTerm) : GTerm := clusterFoldN o (P o) (sends C o P C) C

/-- **The in-cluster fold is the fixup, for every owner.** Subtile `s` is owned by rank `s % C` (`epilogue.py:469`), so
every element of a tile, whichever rank stores it, is the workspace split's value. -/
theorem clusterFold_eq_fixup (C o : Nat) (P : Nat → GTerm) (ho : o < C) : clusterFold C o P = fixup P C := by
  unfold clusterFold
  have key : ∀ n, n ≤ C → clusterFoldN o (P o) (sends C o P C) n = fixup P n := by
    intro n
    induction n with
    | zero => intro _; rfl
    | succ n ih =>
      intro hn
      simp only [clusterFoldN, fixup, ih (by omega)]
      by_cases h : n = o
      · simp [h]
      · simp only [h, if_false]
        rw [← sendSlot_eq_readSlot C o n ho (by omega)]
        rw [sends_spec C o P ho C n (Nat.le_refl C) (by omega) h]
  exact key C (Nat.le_refl C)

theorem clusterFold_owner_free (C o₁ o₂ : Nat) (P : Nat → GTerm) (h₁ : o₁ < C) (h₂ : o₂ < C) :
    clusterFold C o₁ P = clusterFold C o₂ P := by
  rw [clusterFold_eq_fixup C o₁ P h₁, clusterFold_eq_fixup C o₂ P h₂]

/-! ## The block-scale fp8 promotion: grouped or per block

`acc = +0`; per 128-element block `kb` ascending, `acc = fma(mul(s_a, s_b), P_kb, acc)`. With K-contiguous scales and a
grid that fits one wave (`quantized.py:171-172`, a function of `M`), the promotion reads the scales in groups of
`SCALE_GROUP` blocks then a tail (`blockscale_fp8.py:449-530`); otherwise one block per ring stage (`535-575`). -/

/-- Blocks `kb0 .. kb0 + n - 1` folded onto `acc`. -/
def foldBlocksFrom (a : RowData) (b : ColData) (acc : GTerm) (kb0 : Nat) : Nat → GTerm
  | 0 => acc
  | n + 1 => GTerm.fma (blockScale a b (kb0 + n)) (blockPartial32 a b (kb0 + n)) (foldBlocksFrom a b acc kb0 n)

theorem foldBlocksFrom_add (a : RowData) (b : ColData) (acc : GTerm) (kb0 m n : Nat) :
    foldBlocksFrom a b acc kb0 (m + n) = foldBlocksFrom a b (foldBlocksFrom a b acc kb0 m) (kb0 + m) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    show foldBlocksFrom a b acc kb0 (m + n + 1) = _
    simp [foldBlocksFrom, ih, Nat.add_assoc]

theorem foldBlocks_eq_from (a : RowData) (b : ColData) (acc : GTerm) (n : Nat) :
    foldBlocks a b acc n = foldBlocksFrom a b acc 0 n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [foldBlocks, foldBlocksFrom, ih]

/-- `whole` groups of `G` blocks (the inner `for jb` over a group), then `tail` blocks. -/
def groupedPromote (a : RowData) (b : ColData) (G : Nat) (acc : GTerm) : Nat → GTerm
  | 0 => acc
  | g + 1 => foldBlocksFrom a b (groupedPromote a b G acc g) (g * G) G

def promoteGroupedTail (a : RowData) (b : ColData) (G whole tail : Nat) : GTerm :=
  foldBlocksFrom a b (groupedPromote a b G .zero whole) (whole * G) tail

theorem groupedPromote_eq (a : RowData) (b : ColData) (G : Nat) (acc : GTerm) (g : Nat) :
    groupedPromote a b G acc g = foldBlocksFrom a b acc 0 (g * G) := by
  induction g with
  | zero => simp [groupedPromote, foldBlocksFrom]
  | succ g ih => rw [groupedPromote, ih, Nat.succ_mul, foldBlocksFrom_add, Nat.zero_add]

/-- **The scale staging is not in the term**: grouped promotion over `whole * G + tail` blocks is the per-block fold. -/
theorem promoteGrouped_eq_kblock128 (a : RowData) (b : ColData) (G whole tail : Nat) :
    promoteGroupedTail a b G whole tail = kblock128 a b (whole * G + tail) := by
  unfold promoteGroupedTail kblock128
  rw [groupedPromote_eq, foldBlocks_eq_from, foldBlocksFrom_add, Nat.zero_add]

/-! ## The epilogue chain, in the kernel and in the fixup

Scale `s` (`mul.rn`), then the column's bias (`add.rn`), then one conversion. The kernel's scale is
`mul.rn(a_scale, b_scale)` formed on the device (`kernel.py:367`) or the caller's `alpha`; the fixup forms the same
product (`_fixup.py:31-34`) or receives `alpha` as its only scale (`quantized.py:141`). -/

inductive Scale where
  | none
  | tensors
  | alpha
  deriving DecidableEq, Repr

def scaleOf : Scale → Option GTerm
  | .none => none
  | .tensors => some (.mul (.sym "a_scale") (.sym "b_scale"))
  | .alpha => some (.sym "alpha")

/-- `EpilogueChain.apply_pre` then `cvt` (`arithmetic.py:100-115`). -/
def kernelChain (s : Scale) (biased : Bool) (out : String) (n : ColData) (acc : GTerm) : GTerm :=
  let x := match scaleOf s with | some t => GTerm.mul acc t | none => acc
  .cvt out (if biased then .add x (.bias n) else x)

/-- `_fixup._fold`'s epilogue: the scale, the bias, the conversion (`_fixup.py:44-48`). -/
def fixupChain (s : Scale) (biased : Bool) (out : String) (n : ColData) (acc : GTerm) : GTerm :=
  let x := match s with
    | .none => acc
    | .tensors => GTerm.mul acc (.mul (.sym "a_scale") (.sym "b_scale"))
    | .alpha => GTerm.mul acc (.sym "alpha")
  .cvt out (if biased then .add x (.bias n) else x)

theorem fixupChain_eq_kernelChain (s : Scale) (biased : Bool) (out : String) (n : ColData) (acc : GTerm) :
    fixupChain s biased out n acc = kernelChain s biased out n acc := by
  cases s <;> rfl

/-! ## A plan and its class -/

/-- The part of a plan that reaches the arithmetic. The widen choice of the tf32 class (cast pass or converter warps,
`_schedule.widen_in_kernel`, a function of `M`) is absent: both paths apply `cvt.f32.bf16` to the same activation row
(`kernel.py:50-67`, `_quantized/widen.py:20-38`), so the MMA reads the same operand; what the choice can change is the
k-tile, which `kTile` carries. -/
structure Plan where
  inFmt : InFmt
  fam : Family
  fmt : Fmt
  chunks : Nat
  ctaChunks : Bool
  clusterK : Nat
  kTile : Nat
  deriving DecidableEq, Repr

/-- The SM120 kernel has only the direct or workspace register fold, with its 64-element k-tile. -/
def sm120RecordOK (N K : Nat) (p : Plan) : Bool :=
  p.fam != .sm_120 ||
    (p.inFmt == .nvfp4 && p.fmt == .nvfp4_sm120 &&
      !p.ctaChunks && p.clusterK == 1 && p.kTile == 64 && sm120ShapeOK N K p.chunks)

/-- The constraints `can_implement`, `widen_ok` and the schedule put on an admitted record, as the theorems need them.
`Cases.lean` checks every record the Python admits on a grid of shapes against it. -/
def PlanOK (N K : Nat) (p : Plan) : Bool :=
  p.fmt == instrFormat p.inFmt N K p.fam &&
  p.chunks == chunksFor N K p.fmt &&
  0 < p.chunks && K % p.chunks == 0 &&
  (!p.ctaChunks || (2 ≤ p.chunks && p.clusterK == 1)) &&
  (p.clusterK == 1 || (p.clusterK == p.chunks && !p.ctaChunks)) &&
  0 < p.kTile && p.kTile % mmaK p.fmt == 0 &&
  paddedSteps (K / p.chunks) p.kTile (mmaK p.fmt) == classSteps K ⟨p.fmt, p.chunks⟩ &&
  (p.fmt != .e4m3_bs || (K % 128 == 0 && p.kTile == 128)) &&
  sm120RecordOK N K p

/-- The class value of an element (before the chain): the fold of the format's step over the class's padded steps,
chunked when the class is split; the block-scale class folds its 128-element blocks. -/
def classFold (c : GemmClass) (K : Nat) (a : RowData) (b : ColData) : GTerm :=
  if c.fmt = .e4m3_bs then kblock128 a b (K / 128)
  else if c.chunks = 1 then kfoldG (stepOf c.fmt) a b (classSteps K c)
  else kchunkG (stepOf c.fmt) a b c.chunks (classSteps K c)

/-- What the kernel stores for one element before the chain. `o` is the owner rank of the element's subtile under the
in-cluster fold; `G` / `whole` / `tail` the block-scale promotion's grouping (`G = 1` is the per-block ring);
`stale` what an unwritten TMEM running sum holds. -/
def rowOut (p : Plan) (K o G whole tail : Nat) (stale : GTerm) (a : RowData) (b : ColData) : GTerm :=
  let P := chunkFold (stepOf p.fmt) a b (p.kTile / mmaK p.fmt) ((K / p.chunks + p.kTile - 1) / p.kTile)
  if p.fmt = .e4m3_bs then promoteGroupedTail a b G whole tail
  else if p.chunks = 1 then P 0
  else if p.ctaChunks then ctaFold stale P p.chunks
  else if 1 < p.clusterK then clusterFold p.clusterK o P
  else fixup P p.chunks

/-- **Every admitted placement computes its class.** For an admitted plan, any owner rank of the in-cluster fold, any
grouping of the block-scale promotion that covers the K blocks, and whatever an unwritten TMEM stage holds, the element
is the class's fold. -/
theorem rowOut_eq_classFold (N K : Nat) (p : Plan) (hp : PlanOK N K p = true) (o G whole tail : Nat) (stale : GTerm)
    (ho : o < p.clusterK) (hg : whole * G + tail = K / 128) (a : RowData) (b : ColData) :
    rowOut p K o G whole tail stale a b = classFold (classOf p.inFmt N K p.fam) K a b := by
  simp only [PlanOK, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, Bool.or_eq_true, Bool.not_eq_true',
    bne_iff_ne, ne_eq] at hp
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hf, hc⟩, _⟩, _⟩, hcta⟩, hck⟩, _⟩, _⟩, hsteps⟩, _⟩, _⟩ := hp
  have hcls : classOf p.inFmt N K p.fam = ⟨p.fmt, p.chunks⟩ := by simp [classOf, ← hf, ← hc]
  rw [hcls]
  -- every chunk partial the kernel folds is the class's chunk partial
  have hP : chunkFold (stepOf p.fmt) a b (p.kTile / mmaK p.fmt) ((K / p.chunks + p.kTile - 1) / p.kTile)
      = chunkPartialG (stepOf p.fmt) a b (classSteps K ⟨p.fmt, p.chunks⟩) := by
    funext c; rw [chunkFold_eq, ← hsteps]; rfl
  have hfix : fixup (chunkPartialG (stepOf p.fmt) a b (classSteps K ⟨p.fmt, p.chunks⟩)) p.chunks
      = kchunkG (stepOf p.fmt) a b p.chunks (classSteps K ⟨p.fmt, p.chunks⟩) :=
    splitKernelG_eq_kchunkG _ a b _ _ (fun _ => 0)
  unfold rowOut classFold
  simp only [hP]
  by_cases hbs : p.fmt = .e4m3_bs
  · rw [if_pos hbs, if_pos hbs, promoteGrouped_eq_kblock128, hg]
  rw [if_neg hbs, if_neg hbs]
  by_cases h1 : p.chunks = 1
  · rw [if_pos h1, if_pos h1]
    simp [chunkPartialG, kfoldG]
  rw [if_neg h1, if_neg h1]
  by_cases hcc : p.ctaChunks = true
  · have h2 : 2 ≤ p.chunks := by
      rcases hcta with h | h
      · simp [hcc] at h
      · exact h.1
    rw [if_pos hcc, ctaFold_eq_fixup _ _ _ h2, hfix]
  rw [if_neg hcc]
  by_cases hk : 1 < p.clusterK
  · have hck' : p.clusterK = p.chunks := by
      rcases hck with h | h
      · omega
      · exact h.1
    rw [if_pos hk, clusterFold_eq_fixup _ _ _ ho, hck', hfix]
  rw [if_neg hk, hfix]

/-- **Batch invariance across plans.** Any two admitted plans of one weight shape on one part -- chosen for different
batch sizes, so with different tiles, chunk folds, k-tiles, owners, scale stagings or widen paths -- store the same term
for a row's element, given equal row data. -/
theorem plan_invariance (N K : Nat) (p₁ p₂ : Plan) (h₁ : PlanOK N K p₁ = true) (h₂ : PlanOK N K p₂ = true)
    (hin : p₁.inFmt = p₂.inFmt) (hfam : p₁.fam = p₂.fam)
    (o₁ o₂ G₁ G₂ w₁ w₂ t₁ t₂ : Nat) (s₁ s₂ : GTerm) (ho₁ : o₁ < p₁.clusterK) (ho₂ : o₂ < p₂.clusterK)
    (hg₁ : w₁ * G₁ + t₁ = K / 128) (hg₂ : w₂ * G₂ + t₂ = K / 128) (a : RowData) (b : ColData) :
    rowOut p₁ K o₁ G₁ w₁ t₁ s₁ a b = rowOut p₂ K o₂ G₂ w₂ t₂ s₂ a b := by
  rw [rowOut_eq_classFold N K p₁ h₁ o₁ G₁ w₁ t₁ s₁ ho₁ hg₁, rowOut_eq_classFold N K p₂ h₂ o₂ G₂ w₂ t₂ s₂ ho₂ hg₂, hin, hfam]

/-- The launch: row `r` of an `M`-row batch with the plan chosen for `M`. Equal rows give equal elements whatever the
batch sizes and positions (`BIK.GEMM.batch_invariance` with the class as the per-row kernel). -/
theorem batch_invariance (N K : Nat) (inFmt : InFmt) (fam : Family) {M₁ M₂ : Nat}
    (rows₁ : Fin M₁ → RowData) (rows₂ : Fin M₂ → RowData) (r₁ : Fin M₁) (r₂ : Fin M₂) (h : rows₁ r₁ = rows₂ r₂)
    (b : ColData) :
    launch M₁ rows₁ (classFold (classOf inFmt N K fam) K) b r₁ = launch M₂ rows₂ (classFold (classOf inFmt N K fam) K) b r₂ :=
  BIK.GEMM.batch_invariance _ b rows₁ rows₂ r₁ r₂ h

/-! ## SM90: wgmma with a register accumulator

`accumulators.fill(0.0)` and `ACCUMULATE = True` on every wgmma (`_sm90/dense_gemm.py:648-649`): each chunk partial is
the `wgmma16` fold from `+0` (no first-step special case). The chunk count is the shared rule at bf16
(`_sm90/schedule.py:24`); a split or biased plan goes through the workspace fixup (`_sm90/launch.py:42, 85`); the tile
(`pick_tile`, a function of `M`) only places the work. -/

def sm90Fold (C kc : Nat) (biased : Bool) (a : RowData) (b : ColData) : GTerm :=
  let P := fun c => ktileFold GTerm.wgmma16 a b 1 .zero (c * kc) kc
  if 1 < C ∨ biased then fixup P C else P 0

theorem sm90Fold_eq (C kc : Nat) (biased : Bool) (a : RowData) (b : ColData) :
    sm90Fold C kc biased a b
      = if 1 < C ∨ biased then kchunkG GTerm.wgmma16 a b C kc else kfoldG GTerm.wgmma16 a b kc := by
  unfold sm90Fold
  have hP : (fun c => ktileFold GTerm.wgmma16 a b 1 .zero (c * kc) kc) = chunkPartialG GTerm.wgmma16 a b kc := by
    funext c; simp [ktileFold_eq, chunkPartialG]
  by_cases h : 1 < C ∨ biased
  · simp only [h, if_true, hP]
    exact splitKernelG_eq_kchunkG GTerm.wgmma16 a b C kc (fun _ => 0)
  · simp only [h, if_false]
    simp [ktileFold_eq, kfoldG]

/-- The SM90 class is not the SM100 class: a different instruction folds the same K (the fingerprints differ by arch). -/
theorem sm90_ne_sm100 (a : RowData) (b : ColData) : kfoldG GTerm.wgmma16 a b 1 ≠ kfoldG GTerm.mma16 a b 1 := by
  simp [kfoldG, foldStepsG]

/-- The tf32 class is its own class: `kind::tf32` folds 8 elements per step. -/
theorem tf32_ne_bf16 (a : RowData) (b : ColData) : kfoldG GTerm.mma8tf32 a b 2 ≠ kfoldG GTerm.mma16 a b 1 := by
  simp [kfoldG, foldStepsG]

/-! ## SM120: warp-scoped block-scaled mma.sync with a register accumulator

The SM120 NVFP4 step is `mma64bs_sm120`: a warp-scoped block-scaled `mma.sync` m16n8k64
with a register accumulator, not a warpgroup or tcgen05 instruction. A chunk is a fold of
`kc` such steps from `+0` (`ktileFold` with one step per k-tile). With one chunk the
register fold is epilogued in place; with `1 < C` each chunk partial goes to an
index-addressed workspace slot and the ascending `fixup` folds them in chunk order, then
the epilogue applies. The epilogue multiplies by the caller's scalar `alpha` once, only
when present, and then converts once. Which CTA computes a chunk (`σ`) changes no slot
and no order, so it is not in the term. -/

/-- The SM120 epilogue: `mul.rn` by `alpha` when `hasAlpha`, then one `cvt` to `fmt`. -/
def sm120Epilogue (hasAlpha : Bool) (fmt : String) (acc : GTerm) : GTerm :=
  .cvt fmt (if hasAlpha then .mul acc (.sym "alpha") else acc)

/-- The SM120 fold for `C` chunks of `kc` steps, under chunk-to-CTA assignment `σ`: the
direct register fold when there is one chunk, the workspace fixup when `1 < C`, then
the epilogue. -/
def sm120Fold (C kc : Nat) (hasAlpha : Bool) (fmt : String) (_σ : Nat → Nat) (a : RowData) (b : ColData) : GTerm :=
  sm120Epilogue hasAlpha fmt
    (if 1 < C then fixup (fun c => ktileFold GTerm.mma64bs_sm120 a b 1 .zero (c * kc) kc) C
     else ktileFold GTerm.mma64bs_sm120 a b 1 .zero 0 kc)

theorem sm120Fold_eq (C kc : Nat) (hasAlpha : Bool) (fmt : String) (σ : Nat → Nat) (a : RowData) (b : ColData) :
    sm120Fold C kc hasAlpha fmt σ a b
      = sm120Epilogue hasAlpha fmt (if 1 < C then kchunkG GTerm.mma64bs_sm120 a b C kc else kfoldG GTerm.mma64bs_sm120 a b kc) := by
  unfold sm120Fold
  have hP : (fun c => ktileFold GTerm.mma64bs_sm120 a b 1 .zero (c * kc) kc) = chunkPartialG GTerm.mma64bs_sm120 a b kc := by
    funext c; simp [ktileFold_eq, chunkPartialG]
  by_cases h : 1 < C
  · simp only [h, if_true, hP]
    congr 1
    exact splitKernelG_eq_kchunkG GTerm.mma64bs_sm120 a b C kc (fun _ => 0)
  · simp only [h, if_false]
    simp [ktileFold_eq, kfoldG]

theorem sm120Fold_eq_class (C kc : Nat) (hC : 0 < C) (hasAlpha : Bool) (fmt : String) (σ : Nat → Nat) (a : RowData) (b : ColData) :
    sm120Fold C kc hasAlpha fmt σ a b =
      sm120Epilogue hasAlpha fmt (classFold ⟨.nvfp4_sm120, C⟩ (C * (kc * 64)) a b) := by
  rw [sm120Fold_eq]
  have hdiv : C * (kc * 64) / C = kc * 64 := Nat.mul_div_cancel_left (kc * 64) hC
  have hsteps : paddedSteps (kc * 64) 64 64 = kc := by
    unfold paddedSteps
    omega
  by_cases hC1 : C = 1
  · subst C
    simp [classFold, classSteps, hsteps, defaultKTile, mmaK, stepOf]
  · have hCgt : 1 < C := by omega
    simp [classFold, classSteps, hdiv, hsteps, defaultKTile, mmaK, stepOf, hC1, hCgt]

/-- The unsplit SM120 fold also covers a zero-padded final K step, including `K % 64 = 32`. -/
theorem sm120Fold_eq_class_unsplit (K : Nat) (hasAlpha : Bool) (fmt : String) (σ : Nat → Nat) (a : RowData) (b : ColData) :
    sm120Fold 1 (paddedSteps K 64 64) hasAlpha fmt σ a b =
      sm120Epilogue hasAlpha fmt (classFold ⟨.nvfp4_sm120, 1⟩ K a b) := by
  rw [sm120Fold_eq]
  simp [classFold, classSteps, defaultKTile, mmaK, stepOf, kfoldG]

theorem sm120_assignment_irrelevant (C kc : Nat) (hasAlpha : Bool) (fmt : String) (σ τ : Nat → Nat) (a : RowData) (b : ColData) :
    sm120Fold C kc hasAlpha fmt σ a b = sm120Fold C kc hasAlpha fmt τ a b := by
  rw [sm120Fold_eq, sm120Fold_eq]

/-- K remainder of the SM120 class: padded `mma64bs_sm120` steps read zero-filled slices
and finite scale padding, and `hz` states the step's identity on them. The case `K % 64 = 32`
is `steps = K / 64`, `pad = 1`: one zero-filled tail step. -/
theorem sm120_fold_pad {α : Type} (P : Prims α) (a : RowData) (b : ColData) (steps pad : Nat)
    (hz : ∀ (acc : α) (t : Nat), steps ≤ t → P.mma64bs_sm120 acc a t b = acc) :
    eval P (kfoldG GTerm.mma64bs_sm120 a b (steps + pad)) = eval P (kfoldG GTerm.mma64bs_sm120 a b steps) :=
  fold_padG P GTerm.mma64bs_sm120 P.mma64bs_sm120 (fun _ _ _ _ => rfl) a b steps pad hz

/-- Batch invariance of the SM120 fold: `sm120Fold` takes no batch size, so equal rows
give equal outputs whatever the batch sizes and positions. -/
theorem sm120_batch_invariance (C kc : Nat) (hasAlpha : Bool) (fmt : String) (σ : Nat → Nat)
    {M₁ M₂ : Nat} (rows₁ : Fin M₁ → RowData) (rows₂ : Fin M₂ → RowData) (r₁ : Fin M₁) (r₂ : Fin M₂)
    (h : rows₁ r₁ = rows₂ r₂) (b : ColData) :
    launch M₁ rows₁ (fun a b => sm120Fold C kc hasAlpha fmt σ a b) b r₁
      = launch M₂ rows₂ (fun a b => sm120Fold C kc hasAlpha fmt σ a b) b r₂ :=
  BIK.GEMM.batch_invariance _ b rows₁ rows₂ r₁ r₂ h

/-- The SM120 class is not the SM100 class: a warp-scoped `mma.sync` folds the same K as
the tcgen05 `mma64bs` step, but the two are different opaque primitives. -/
theorem sm120_ne_sm100 (a : RowData) (b : ColData) : kfoldG GTerm.mma64bs_sm120 a b 1 ≠ kfoldG GTerm.mma64bs a b 1 := by
  simp [kfoldG, foldStepsG]

/-- The SM120 class is not the SM107 class: one 64-element step against the 128-element
`mma128bs` step. -/
theorem sm120_ne_sm107 (a : RowData) (b : ColData) : kfoldG GTerm.mma64bs_sm120 a b 1 ≠ kfoldG GTerm.mma128bs a b 1 := by
  simp [kfoldG, foldStepsG]

/-- The SM120 pure-shape check and its 64-element padded step count. -/
def sm120PlanOK (N K C steps : Nat) : Bool :=
  sm120ShapeOK N K C && (steps == paddedSteps (K / C) 64 64)

theorem sm120PlanOK_accepts_partial_tail : sm120PlanOK 128 96 1 2 = true := by decide

theorem sm120PlanOK_rejects_invalid_shapes :
    sm120PlanOK 12 256 1 4 = false ∧ sm120PlanOK 128 48 1 1 = false := by decide

theorem sm120PlanOK_rejects_overflow :
    sm120PlanOK (2 ^ 31) 256 1 4 = false ∧ sm120PlanOK 8192 (2 ^ 31) 1 33554432 = false := by decide

theorem sm120PlanOK_rejects_padded_overflow :
    sm120PlanOK (2 ^ 31 - 8) 32 1 1 = false ∧ sm120PlanOK 128 (2 ^ 31 - 32) 1 33554432 = false := by decide

theorem sm120PlanOK_rejects_invalid_dimensions :
    sm120PlanOK 0 256 1 4 = false ∧ sm120PlanOK 128 0 1 0 = false ∧
    sm120PlanOK 128 256 0 0 = false ∧ sm120PlanOK 128 256 1 3 = false ∧
    sm120PlanOK 128 4096 1 64 = false ∧ sm120PlanOK 128 96 2 1 = false := by decide

theorem sm120_genericPlan_rejects_invalid_records :
    PlanOK 12 256 { inFmt := .nvfp4, fam := .sm_120, fmt := .nvfp4_sm120, chunks := 1, ctaChunks := false, clusterK := 1, kTile := 64 } = false ∧
    PlanOK 128 4096 { inFmt := .nvfp4, fam := .sm_120, fmt := .nvfp4_sm120, chunks := 2, ctaChunks := true, clusterK := 1, kTile := 64 } = false := by decide

end BIGemm
