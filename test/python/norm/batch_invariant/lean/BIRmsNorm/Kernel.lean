-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import BIRmsNorm.Class

/-! The kernel's placements of a class (`python/cudnn/norm/batch_invariant/kernel.py`, `_knobs.py`) compute the class.

A placement factors the `L` lanes as `L = C * T * K`: `C` CTAs of a cluster, `T = 2^lt` threads of a row in each CTA,
`K` lanes per thread. Thread `t` of CTA `c` holds lane `c * L / C + t + i * T` in slot `i` (`_knobs.py:6-17`). Modelled
orders, each against the kernel source:

* lane folds: granule `g` of slot `i`, round `j`, is `t + (i*T + j*L/C)` in a single CTA and `lo + t + (i*T + j*L)` in
  CTA `c` of a cluster, `lo = c * L / C`; elements ascending; the last round of a ragged class is skipped past the row
  (`kernel.py:631-646`, `_fold_granule` `kernel.py:495-511`, `lo` at `kernel.py:945-952`);
* the butterfly: `shfl.sync.bfly` with offsets `1, 2, ...` below the group size on the row-local thread index
  (`kernel.py:661-669`; `r_in`, `t`, `lane` at `kernel.py:910-912`);
* single CTA: lane 0 of warp `w` writes slot `i`'s group sum to `red[w + i * T/32]`, and every thread folds `red[0..]`
  in ascending order (`kernel.py:671-680`);
* cluster: lane `d` of each warp pushes its group sums to CTA `d` at `_group_slot(group)`, and each CTA folds them by
  `_fold_groups`: flat, or by blocks of 32 when there are several (`kernel.py:681-697`, `515-541`);
* the block amax of a quantized output: per granule, then by xor shuffles across the lanes of the block
  (`_block_amaxes`, `kernel.py:1298-1314`).

Not modelled, since they move data but no arithmetic: rows per CTA beyond keeping each row's shuffles inside its
threads (`row_partner`), staging through shared memory (`stages`, `x_regs`), persistent walks and `one_wave` grids,
and the memory ordering of the cluster pushes (an mbarrier that expects every group's bytes, `kernel.py:684-696`).
The GPU tests cover those. -/

namespace BIRmsNorm

/-- `shfl.sync.bfly` with offset `o < 32` reads lane `(τ % 32) ^ o` of thread `τ`'s warp: thread `τ ^ o`. -/
theorem shfl_src (τ o : Nat) (ho : o < 32) : 32 * (τ / 32) + ((τ % 32) ^^^ o) = τ ^^^ o := by
  have h := xor_low (k := 5) (τ / 32) (Nat.mod_lt τ (by decide)) ho
  simp only [show (2 : Nat) ^ 5 = 32 from rfl] at h
  rw [← h, Nat.div_add_mod]

/-- Rows of `T = 2^lt` threads: an offset below `T` keeps thread `t` of row `r` inside its row. -/
theorem row_partner (r t o lt : Nat) (ht : t < 2 ^ lt) (ho : o < 2 ^ lt) :
    (2 ^ lt * r + t) ^^^ o = 2 ^ lt * r + (t ^^^ o) :=
  xor_low r ht ho

structure Plan where
  C : Nat
  T : Nat
  K : Nat
  R : Nat
  lt : Nat
  deriving DecidableEq, Repr

variable {α : Type} (P : Prims α)

/-- Granule of slot `i`, round `j`, of thread `t` in CTA `cta` (`kernel.py:636-639`). -/
def kGran (c : Cls) (p : Plan) (cta t i j : Nat) : Nat :=
  if p.C = 1 then t + (i * p.T + j * (c.L / p.C)) else cta * (c.L / p.C) + t + (i * p.T + j * c.L)

/-- The lane fold of slot `i` (`kernel.py:631-646`). -/
def kFold (c : Cls) (p : Plan) (cta t i : Nat) : Nat → α
  | 0 => P.zero
  | j + 1 =>
    if c.G % c.L ≠ 0 ∧ j = c.J - 1 then
      (if kGran c p cta t i j < c.G then granFold P c.V (kGran c p cta t i j) (kFold c p cta t i j) c.V
       else kFold c p cta t i j)
    else granFold P c.V (kGran c p cta t i j) (kFold c p cta t i j) c.V

/-- Slot `i`'s value after the butterfly, as a function of the row-local thread index (`kernel.py:661-669`). -/
def kSum (c : Cls) (p : Plan) (cta i t : Nat) : α :=
  bfly P.add (fun t' => kFold P c p cta t' i c.J) c.s t

/-- The group sums of the row's warps; group `q` comes from warp `q % W` of slot `q / W` in a single CTA, and in a
cluster from CTA `q / (W K)` by lane `d`, the receiving CTA's rank. -/
def kGroup (c : Cls) (p : Plan) (d q : Nat) : α :=
  let W := p.T / 32
  if p.C = 1 then kSum P c p 0 (q / W) (32 * (q % W))
  else kSum P c p (q / (W * p.K)) (q % (W * p.K) / W) (32 * (q % (W * p.K) % W) + d)

/-- `rstd`'s input in thread `t` of CTA `d`. -/
def kTotal (c : Cls) (p : Plan) (d t : Nat) : α :=
  if c.groups = 1 then kSum P c p 0 0 t
  else if p.C = 1 ∨ c.blocks = 1 then chain P (kGroup P c p d) (c.groups - 1)
  else chain P (fun b => chain P (fun k => kGroup P c p d (32 * b + k)) 31) (c.blocks - 1)

/-- Where a cluster CTA stores group `g`'s sum (`_group_slot`, `kernel.py:515-522`). -/
def groupSlot (blocks g : Nat) : Nat := if blocks > 1 then g % 32 * blocks + g / 32 else g

theorem groupSlot_read (B b k : Nat) (hB : 1 < B) (hk : k < 32) : groupSlot B (32 * b + k) = k * B + b := by
  simp only [groupSlot, if_pos hB]
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hk, Nat.mul_add_div (by decide), Nat.div_eq_of_lt hk, Nat.add_zero]

/-- Distinct groups get distinct slots, so every read finds the one group it expects. -/
theorem groupSlot_injective (B g g' : Nat) (hg : g / 32 < B) (hg' : g' / 32 < B) (h : groupSlot B g = groupSlot B g') :
    g = g' := by
  unfold groupSlot at h
  split at h
  · have hm := Nat.mod_lt g (show 32 > 0 by decide)
    have hm' := Nat.mod_lt g' (show 32 > 0 by decide)
    have e1 : (g % 32 * B + g / 32) / B = g % 32 := by
      rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hg, Nat.add_zero]
    have e2 : (g' % 32 * B + g' / 32) / B = g' % 32 := by
      rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hg', Nat.add_zero]
    have hmod : g % 32 = g' % 32 := by rw [← e1, ← e2, h]
    rw [hmod] at h
    have hdiv : g / 32 = g' / 32 := by omega
    rw [← Nat.div_add_mod g 32, ← Nat.div_add_mod g' 32, hmod, hdiv]
  · exact h

/-- A single CTA writes group `w + i W` from warp `w`, slot `i`: distinct writers, distinct slots. -/
theorem warpSlot_injective (W w w' i i' : Nat) (hw : w < W) (hw' : w' < W) (h : w + i * W = w' + i' * W) :
    w = w' ∧ i = i' := by
  have e : ∀ x y, x < W → (x + y * W) / W = y ∧ (x + y * W) % W = x := by
    intro x y hx
    constructor
    · rw [Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hx, Nat.zero_add]
    · rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hx]
  have a := e w i hw
  have b := e w' i' hw'
  rw [h] at a
  exact ⟨by rw [← a.2, b.2], by rw [← a.1, b.1]⟩

/-! ### Admissible placements -/

/-- The block widths (in granules, `2^b`) of a block-scaled output: within a warp's shuffles of one row, and whole
blocks of granules (`make_config`, `kernel.py:283-287`). -/
def QuantOK (c : Cls) (p : Plan) : Option Nat → Prop
  | none => True
  | some b => 2 ^ b ≤ p.T ∧ c.G % 2 ^ b = 0

instance (c : Cls) (p : Plan) : (lb : Option Nat) → Decidable (QuantOK c p lb)
  | none => inferInstanceAs (Decidable True)
  | some b => inferInstanceAs (Decidable (2 ^ b ≤ p.T ∧ c.G % 2 ^ b = 0))

abbrev PlanOK (eb : Nat) (c : Cls) (p : Plan) (lb : Option Nat) : Prop :=
  classOf c.H eb = (c.V, c.L) ∧ 0 < c.V ∧ 0 < c.G ∧ c.S = min c.L 32 ∧ c.L % c.S = 0 ∧
  p.C * p.T * p.K = c.L ∧ 0 < p.C ∧ 0 < p.K ∧ p.T = 2 ^ p.lt ∧ c.S ≤ p.T ∧
  (p.C = 1 → c.groups ≤ 32) ∧ (1 < p.C → c.L / p.C % 32 = 0 ∧ p.R = 1 ∧ p.C ≤ 32) ∧
  (1 < c.groups → p.T % 32 = 0) ∧ (32 < c.groups → c.groups % 32 = 0) ∧ QuantOK c p lb

/-! ### Lane folds -/

def laneOf (c : Cls) (p : Plan) (cta t i : Nat) : Nat := cta * (c.L / p.C) + t + i * p.T

section
variable {eb : Nat} {c : Cls} {p : Plan} {lb : Option Nat}

theorem cta_lanes (h : PlanOK eb c p lb) : c.L / p.C = p.T * p.K := by
  obtain ⟨-, -, -, -, -, hL, hC, -⟩ := id h
  rw [← hL, Nat.mul_assoc, Nat.mul_div_cancel_left _ hC]

theorem L_pos (h : PlanOK eb c p lb) : 0 < c.L := by
  obtain ⟨-, -, -, -, -, hL, hC, hK, hT, -⟩ := id h
  rw [← hL, hT]
  exact Nat.mul_pos (Nat.mul_pos hC (Nat.two_pow_pos _)) hK

theorem T_le_L (h : PlanOK eb c p lb) : p.T ≤ c.L := by
  obtain ⟨-, -, -, -, -, hL, hC, hK, -⟩ := id h
  rw [← hL]
  exact Nat.le_trans (Nat.le_mul_of_pos_left p.T hC) (Nat.le_mul_of_pos_right _ hK)

theorem S_eq_32 (h : PlanOK eb c p lb) (hg : 1 < c.groups) : c.S = 32 := by
  have hL0 := L_pos h
  obtain ⟨-, -, -, hS, -⟩ := id h
  rcases Nat.lt_or_ge 32 c.L with h' | h'
  · rw [hS, Nat.min_eq_right (by omega)]
  · exfalso
    unfold Cls.groups at hg
    rw [hS, Nat.min_eq_left h', Nat.div_self hL0] at hg
    omega

theorem laneOf_eq (h : PlanOK eb c p lb) (cta t i : Nat) : laneOf c p cta t i = p.T * (cta * p.K + i) + t := by
  rw [laneOf, cta_lanes h, Nat.mul_add, Nat.mul_comm p.T (cta * p.K), Nat.mul_assoc, Nat.mul_comm p.K p.T,
    Nat.mul_comm i p.T]
  omega

theorem laneOf_lt (h : PlanOK eb c p lb) {cta t i : Nat} (hc : cta < p.C) (ht : t < p.T) (hi : i < p.K) :
    laneOf c p cta t i < c.L := by
  obtain ⟨-, -, -, -, -, hL, -⟩ := id h
  rw [laneOf_eq h]
  have h1 : p.T * (cta * p.K + i) + t < p.T * (cta * p.K + i + 1) := by rw [Nat.mul_succ]; omega
  have h2 : cta * p.K + i + 1 ≤ p.C * p.K := by
    have := Nat.mul_le_mul_right p.K (show cta + 1 ≤ p.C by omega)
    rw [Nat.succ_mul] at this; omega
  have h3 := Nat.mul_le_mul_left p.T h2
  rw [← hL, Nat.mul_comm p.C p.T, Nat.mul_assoc]
  omega

theorem kGran_eq {cta : Nat} (hc : cta < p.C) (t i j : Nat) :
    kGran c p cta t i j = laneOf c p cta t i + j * c.L := by
  unfold kGran laneOf
  split
  · rename_i h1
    have : cta = 0 := by omega
    subst this
    rw [h1, Nat.div_one]; omega
  · omega

/-- Rounds before the last stay inside the row: `(J - 1) L < G`. -/
theorem rounds_lt (hL : 0 < c.L) (hG : 0 < c.G) : (c.J - 1) * c.L < c.G := by
  have := Nat.div_mul_le_self (c.G + c.L - 1) c.L
  rw [Nat.mul_sub_right_distrib, Nat.one_mul]
  unfold Cls.J
  omega

theorem kFold_eq (h : PlanOK eb c p lb) {cta t i : Nat} (hc : cta < p.C) (ht : t < p.T) (hi : i < p.K) :
    ∀ j, j ≤ c.J → kFold P c p cta t i j = laneFold P c.V c.L c.G (laneOf c p cta t i) j := by
  have hl := laneOf_lt h hc ht hi
  have hG : 0 < c.G := h.2.2.1
  have hL : 0 < c.L := by omega
  intro j
  induction j with
  | zero => intro _; rfl
  | succ j ih =>
    intro hj
    simp only [kFold, laneFold, kGran_eq hc, ih (by omega)]
    split
    · rfl
    · rename_i hn
      have hin : laneOf c p cta t i + j * c.L < c.G := by
        have hlt : laneOf c p cta t i + j * c.L < (j + 1) * c.L := by rw [Nat.succ_mul]; omega
        by_cases hr : c.G % c.L = 0
        · have hJ : c.J * c.L = c.G := by
            unfold Cls.J
            obtain ⟨m, hm⟩ := Nat.dvd_of_mod_eq_zero hr
            rw [hm, show c.L * m + c.L - 1 = c.L * m + (c.L - 1) by omega, Nat.mul_add_div hL,
              Nat.div_eq_of_lt (by omega), Nat.add_zero, Nat.mul_comm]
          have := Nat.mul_le_mul_right c.L hj
          omega
        · have hjJ : j + 1 ≤ c.J - 1 := by omega
          have := Nat.mul_le_mul_right c.L hjJ
          have := rounds_lt hL hG
          omega
      rw [if_pos hin]

/-! ### The butterfly -/

/-- A butterfly on the threads of a row is the class butterfly on the lanes they hold. -/
theorem bfly_shift (op : α → α → α) (f : Nat → α) (g : Nat → α) (a lt : Nat)
    (hg : ∀ t, t < 2 ^ lt → g t = f (2 ^ lt * a + t)) :
    ∀ k t, 2 ^ k ≤ 2 ^ lt → t < 2 ^ lt → bfly op g k t = bfly op f k (2 ^ lt * a + t) := by
  intro k
  induction k with
  | zero => intro t _ ht; exact hg t ht
  | succ k ih =>
    intro t hk ht
    have hk' : 2 ^ k < 2 ^ lt := Nat.lt_of_lt_of_le (Nat.pow_lt_pow_succ (by decide)) hk
    have hx : t ^^^ 2 ^ k < 2 ^ lt := Nat.xor_lt_two_pow ht hk'
    simp only [bfly]
    rw [ih t (Nat.le_of_lt hk') ht, ih _ (Nat.le_of_lt hk') hx, xor_low a ht hk']

theorem kSum_eq (h : PlanOK eb c p lb) {cta t i : Nat} (hc : cta < p.C) (ht : t < p.T) (hi : i < p.K) :
    kSum P c p cta i t = groupSum P c (laneOf c p cta t i / c.S) := by
  obtain ⟨-, -, -, -, -, -, -, -, hT, hST, -⟩ := id h
  have hT' : p.T = 2 ^ p.lt := hT
  unfold kSum groupSum
  rw [hT'] at ht
  rw [bfly_shift P.add (laneSum P c) _ (cta * p.K + i) p.lt
      (fun t' ht' => by rw [kFold_eq P h hc (by omega) hi c.J (Nat.le_refl _), laneSum, laneOf_eq h, hT'])
      c.s t (by rw [← hT']; exact hST) ht]
  apply bfly_block P.add P.add_comm
  · rw [← hT', ← laneOf_eq h]
    show laneOf c p cta t i / c.S = c.S * (laneOf c p cta t i / c.S) / c.S
    rw [Nat.mul_div_cancel_left _ (show 0 < c.S from Nat.two_pow_pos c.s)]
  · intro _ _; rfl

/-! ### The fold of the group sums -/

theorem chain_congr (f f' : Nat → α) : ∀ n, (∀ q, q ≤ n → f q = f' q) → chain P f n = chain P f' n := by
  intro n
  induction n with
  | zero => intro hf; exact hf 0 (Nat.le_refl _)
  | succ n ih => intro hf; simp only [chain]; rw [ih (fun q hq => hf q (by omega)), hf (n + 1) (Nat.le_refl _)]

theorem kGroup_eq (h : PlanOK eb c p lb) (hg : 1 < c.groups) {d q : Nat} (hd : d < p.C) (hq : q < c.groups) :
    kGroup P c p d q = groupSum P c q := by
  obtain ⟨-, -, -, -, -, hL, hC, hK, hT, hST, hC1, hCl, hT32, -⟩ := id h
  have hT32 := hT32 hg
  have hS32 := S_eq_32 h hg
  obtain ⟨W, hW⟩ := Nat.dvd_of_mod_eq_zero hT32
  have hW0 : 0 < W := by omega
  have hWd : p.T / 32 = W := by rw [hW, Nat.mul_div_cancel_left _ (by decide)]
  have hgroups : c.groups = p.C * (W * p.K) := by
    unfold Cls.groups
    rw [hS32, ← hL, hW, Nat.mul_assoc, Nat.mul_assoc, Nat.mul_comm p.C, Nat.mul_assoc,
      Nat.mul_div_cancel_left _ (by decide), Nat.mul_comm (W * p.K)]
  unfold kGroup
  simp only [hWd]
  split
  · rename_i h1
    rw [h1, Nat.one_mul] at hgroups
    have hi : q / W < p.K := by
      apply Nat.div_lt_of_lt_mul; rw [← hgroups]; exact hq
    have ht : 32 * (q % W) < p.T := by rw [hW]; exact Nat.mul_lt_mul_of_pos_left (Nat.mod_lt q hW0) (by decide)
    rw [kSum_eq P h (by omega) ht hi]
    congr 1
    have hl : laneOf c p 0 (32 * (q % W)) (q / W) = 32 * q := by
      rw [laneOf_eq h, hW, Nat.zero_mul, Nat.zero_add, Nat.mul_assoc, ← Nat.mul_add, Nat.div_add_mod]
    rw [hl, hS32, Nat.mul_div_cancel_left _ (by decide)]
  · rename_i h1
    have hd32 : d < 32 := by have := (hCl (by omega)).2.2; omega
    have hWK : 0 < W * p.K := Nat.mul_pos hW0 hK
    have hcta : q / (W * p.K) < p.C := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, ← hgroups]; exact hq)
    have hrem := Nat.mod_lt q hWK
    have hi : q % (W * p.K) / W < p.K := Nat.div_lt_of_lt_mul hrem
    have hw := Nat.mod_lt (q % (W * p.K)) hW0
    have ht : 32 * (q % (W * p.K) % W) + d < p.T := by
      rw [hW]
      have : q % (W * p.K) % W + 1 ≤ W := hw
      have := Nat.mul_le_mul_left 32 this
      rw [Nat.mul_succ] at this; omega
    rw [kSum_eq P h hcta ht hi]
    congr 1
    -- lane `32 q + d`
    have hlane : laneOf c p (q / (W * p.K)) (32 * (q % (W * p.K) % W) + d) (q % (W * p.K) / W) = 32 * q + d := by
      rw [laneOf_eq h, hW]
      have e1 := Nat.div_add_mod q (W * p.K)
      have e2 := Nat.div_add_mod (q % (W * p.K)) W
      have : 32 * W * (q / (W * p.K) * p.K + q % (W * p.K) / W) + (32 * (q % (W * p.K) % W) + d)
          = 32 * ((W * p.K) * (q / (W * p.K)) + (W * (q % (W * p.K) / W) + q % (W * p.K) % W)) + d := by
        simp only [Nat.mul_add]; ac_rfl
      rw [this, e2, e1]
    rw [hlane, hS32, Nat.mul_add_div (by decide), Nat.div_eq_of_lt hd32, Nat.add_zero]

/-- **Every thread of every placement folds the class's sum of squares.** -/
theorem kTotal_eq (h : PlanOK eb c p lb) {d t : Nat} (hd : d < p.C) (ht : t < p.T) : kTotal P c p d t = ssq P c := by
  have hh := h
  obtain ⟨-, -, -, hS, hLS, hL, hC, hK, hT, hST, hC1, hCl, -, h32, -⟩ := hh
  unfold kTotal ssq
  split
  · rename_i hg
    -- one group: `L ≤ 32`, a single CTA of one slot
    have hLle : c.L ≤ 32 := by
      unfold Cls.groups at hg
      rcases Nat.lt_or_ge 32 c.L with h' | h'
      · rw [hS, Nat.min_eq_right (by omega)] at hg
        have := Nat.div_add_mod c.L 32
        have : c.L % 32 = 0 := by rw [hS, Nat.min_eq_right (by omega)] at hLS; exact hLS
        omega
      · exact h'
    have hSL : c.S = c.L := by rw [hS, Nat.min_eq_left hLle]
    have hTL : p.T = c.L := by have := T_le_L h; omega
    have hCK : p.C * p.K = 1 := by
      rw [Nat.mul_comm p.C, Nat.mul_assoc, hTL] at hL
      exact Nat.eq_of_mul_eq_mul_left (L_pos h) (hL.trans (Nat.mul_one c.L).symm)
    have hK1 : p.K = 1 := by have := Nat.le_mul_of_pos_left p.K hC; omega
    have hb : c.blocks = 1 := by unfold Cls.blocks; rw [hg]
    have hbl : c.blockLen = 1 := by unfold Cls.blockLen; rw [hg]; rfl
    have hl : laneOf c p 0 t 0 / c.S = 0 := by
      rw [laneOf_eq h, hK1, Nat.zero_mul, Nat.zero_add, Nat.mul_zero, Nat.zero_add]
      exact Nat.div_eq_of_lt (by omega)
    rw [kSum_eq P h (by omega) ht (by omega), hl, hb]
    simp only [Nat.sub_self, chain, blockSum, hbl, Nat.mul_zero, Nat.add_zero]
  · rename_i hg
    have hg1 : 1 < c.groups := by
      have hS0 : 0 < c.S := Nat.two_pow_pos c.s
      have : 1 ≤ c.groups := by
        unfold Cls.groups
        rw [Nat.le_div_iff_mul_le hS0, Nat.one_mul, hS]
        exact Nat.min_le_left _ _
      omega
    split
    · rename_i hCb
      have hb : c.blocks = 1 := by
        rcases hCb with h1 | h1
        · have := hC1 h1; show (c.groups + 31) / 32 = 1; omega
        · exact h1
      have hbl : c.blockLen = c.groups := by
        have : (c.groups + 31) / 32 = 1 := hb
        show min c.groups 32 = c.groups
        rw [Nat.min_eq_left (by omega)]
      simp only [hb, Nat.sub_self, chain, blockSum, hbl, Nat.mul_zero, Nat.zero_add]
      exact chain_congr P _ _ _ (fun q hq => kGroup_eq P h hg1 hd (by omega))
    · rename_i hCb
      have hblk : 1 < c.blocks := by
        have : 1 ≤ (c.groups + 31) / 32 := by omega
        have : c.blocks ≠ 1 := fun e => hCb (.inr e)
        exact Nat.lt_of_le_of_ne (by assumption) (Ne.symm this)
      have hgr : 32 < c.groups := by have : 1 < (c.groups + 31) / 32 := hblk; omega
      have hdiv := h32 hgr
      have hbl : c.blockLen = 32 := by show min c.groups 32 = 32; rw [Nat.min_eq_right (by omega)]
      unfold blockSum
      rw [hbl]
      apply chain_congr P
      intro b hb
      apply chain_congr P
      intro k hk
      apply kGroup_eq P h hg1 hd
      have : (c.groups + 31) / 32 = c.groups / 32 := by omega
      unfold Cls.blocks at hb
      rw [this] at hb
      have := Nat.div_add_mod c.groups 32
      omega

/-- Y: an element of granule `g` of the thread's slot `i`, round `j`, is the class's. -/
theorem kY_eq (h : PlanOK eb c p lb) {d t : Nat} (hd : d < p.C) (ht : t < p.T) (e : Nat) :
    P.y e (P.rstd (kTotal P c p d t)) = yOf P c e := by
  rw [kTotal_eq P h hd ht, yOf]

/-! ### The block amax of a quantized output -/

/-- Thread `t`'s amax of its granule of slot `i`, round `j`, after the shuffles across the block's `2^b` lanes; a
granule past the row carries values `past` that are never stored. -/
def kAmax (c : Cls) (p : Plan) (b : Nat) (past : Nat → α) (d i j t : Nat) : α :=
  bfly P.fmax (fun t' =>
    if kGran c p d t' i j < c.G then
      granAmax P c.V (fun e => P.y e (P.rstd (kTotal P c p d t'))) (kGran c p d t' i j) (c.V - 1)
    else past (kGran c p d t' i j)) b t

theorem kAmax_eq (h : PlanOK eb c p (some b)) (past : Nat → α) {d t i j : Nat} (hd : d < p.C) (ht : t < p.T)
    (hg : kGran c p d t i j < c.G) :
    kAmax P c p b past d i j t = blockAmax P c b (kGran c p d t i j / 2 ^ b) := by
  have hh := h
  obtain ⟨-, -, -, -, -, hL, -, -, hT, -, -, -, -, -, hq⟩ := hh
  obtain ⟨hbT, hGb⟩ := hq
  have hbase : ∀ t', kGran c p d t' i j = 2 ^ p.lt * (d * p.K + i + j * (p.C * p.K)) + t' := by
    intro t'
    rw [kGran_eq hd, laneOf_eq h, ← hT, ← hL]
    simp only [Nat.mul_add]; ac_rfl
  let f : Nat → α := fun m => if m < c.G then granAmax P c.V (yOf P c) m (c.V - 1) else past m
  unfold kAmax blockAmax
  rw [hT] at ht hbT
  rw [bfly_shift P.fmax f _ (d * p.K + i + j * (p.C * p.K)) p.lt (fun t' ht' => by
      show _ = f _
      rw [← hbase t']
      simp only [f]
      split
      · rw [kTotal_eq P h hd (by rw [hT]; exact ht')]; rfl
      · rfl) b t hbT ht]
  rw [← hbase t]
  apply bfly_block P.fmax P.fmax_comm
  · rw [Nat.mul_div_cancel_left _ (Nat.two_pow_pos b)]
  · intro m hm
    have hmG : m < c.G := by
      obtain ⟨n, hn⟩ := Nat.dvd_of_mod_eq_zero hGb
      have h1 : kGran c p d t i j / 2 ^ b < n := Nat.div_lt_of_lt_mul (by rw [← hn]; exact hg)
      rw [← hm] at h1
      have := Nat.div_add_mod m (2 ^ b)
      have := Nat.mod_lt m (Nat.two_pow_pos b)
      have := Nat.mul_le_mul_left (2 ^ b) (show m / 2 ^ b + 1 ≤ n by omega)
      rw [Nat.mul_succ] at this
      omega
    simp only [f, if_pos hmG]

end

/-- **Plan invariance**: two admissible placements of a class compute the same `rstd` input, Y and block amaxes. -/
theorem plan_invariance {eb : Nat} {c : Cls} {p p' : Plan} {lb lb' : Option Nat} (h : PlanOK eb c p lb)
    (h' : PlanOK eb c p' lb') {d t d' t' : Nat} (hd : d < p.C) (ht : t < p.T) (hd' : d' < p'.C) (ht' : t' < p'.T) :
    kTotal P c p d t = kTotal P c p' d' t' := by
  rw [kTotal_eq P h hd ht, kTotal_eq P h' hd' ht']

end BIRmsNorm
