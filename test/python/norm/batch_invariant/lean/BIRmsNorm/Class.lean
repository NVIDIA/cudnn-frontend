-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import BIRmsNorm.Bits

/-! The batch-invariant RMSNorm class (`python/cudnn/norm/batch_invariant/_spec.py`, module docstring steps 1-4 and
`class_for`, lines 326-345), as values of an arbitrary carrier `α`.

The primitives are opaque. The only laws assumed are that `add.rn` and `fmax` are commutative, which IEEE-754 binary32
arithmetic satisfies bit for bit (a NaN result is the canonical NaN on the GPU). A row's elements enter only through
`sq i` (`fma.rn(x[i], x[i], acc)`) and `y i` (element `i` of Y, its leaf, from `rstd`), so a row's output is a function
of its own elements. With a residual add, `x[i]` is the row's own rounded (or FP32) sum, so the same holds.

Correctness of the arithmetic is not modelled: `rstd` stands for the whole chain
`div.rn(1, sqrt.rn(add.rn(div.rn(ssq, H), eps)))`, which the kernel evaluates by a chain that depends on `H` only
(`kernel.py:750-758`), and the codes and scales of a quantized output are functions of a granule's leaves and its
block's amax. -/

namespace BIRmsNorm

structure Prims (α : Type) where
  zero : α
  /-- `fma.rn(x[i], x[i], acc)` for the row's widened element `i`. -/
  sq : Nat → α → α
  add : α → α → α
  add_comm : ∀ a b, add a b = add b a
  /-- `rstd` from the sum of squares, for the class's `H` and the launch's `eps`. -/
  rstd : α → α
  /-- Element `i` of Y (the leaf a quantized output encodes) from `rstd`. -/
  y : Nat → α → α
  fabs : α → α
  fmax : α → α → α
  fmax_comm : ∀ a b, fmax a b = fmax b a

variable {α : Type} (P : Prims α)

/-- Step 2, one granule: elements `g*V, ..., g*V + n - 1` in ascending order onto `acc`. -/
def granFold (V g : Nat) (acc : α) : Nat → α
  | 0 => acc
  | n + 1 => P.sq (g * V + n) (granFold V g acc n)

/-- Step 2: lane `l` folds its granules `l, l + L, l + 2L, ...` below `G` in ascending order, from +0. -/
def laneFold (V L G l : Nat) : Nat → α
  | 0 => P.zero
  | j + 1 => if l + j * L < G then granFold P V (l + j * L) (laneFold V L G l j) V else laneFold V L G l j

/-- Step 3: the butterfly, `s[l] = op(s[l], s[l ^ 2^k])` for `k = 0, 1, ...`. -/
def bfly (op : α → α → α) (f : Nat → α) : Nat → Nat → α
  | 0, l => f l
  | k + 1, l => op (bfly op f k l) (bfly op f k (l ^^^ 2 ^ k))

/-- `f 0 + f 1 + ... + f n`, added in ascending order from `f 0`. -/
def chain (f : Nat → α) : Nat → α
  | 0 => f 0
  | n + 1 => P.add (chain f n) (f (n + 1))

/-- **The butterfly ends with one value per aligned block**: every lane of a block of `2^k` lanes holds the same value
after `k` steps, for any commutative `op`, and it depends only on `f` over that block. -/
theorem bfly_block (op : α → α → α) (hc : ∀ a b, op a b = op b a) :
    ∀ (k : Nat) (f f' : Nat → α) (l l' : Nat), l / 2 ^ k = l' / 2 ^ k →
      (∀ m, m / 2 ^ k = l / 2 ^ k → f m = f' m) → bfly op f k l = bfly op f' k l' := by
  intro k
  induction k with
  | zero =>
    intro f f' l l' h hf
    simp only [Nat.pow_zero, Nat.div_one] at h hf
    subst h
    exact hf l rfl
  | succ k ih =>
    intro f f' l l' h hf
    obtain ⟨q, b, r, hb, hr, rfl⟩ := split_bit l k
    obtain ⟨q', b', r', hb', hr', rfl⟩ := split_bit l' k
    have hP : 0 < 2 ^ k := Nat.two_pow_pos k
    have hlt : ∀ c s, c < 2 → s < 2 ^ k → 2 ^ k * c + s < 2 ^ (k + 1) := by
      intro c s hc hs
      rw [Nat.pow_succ]
      have : c ≤ 1 := by omega
      have := Nat.mul_le_mul_left (2 ^ k) this
      omega
    have hdiv1 : ∀ x c s, c < 2 → s < 2 ^ k → (2 ^ (k + 1) * x + (2 ^ k * c + s)) / 2 ^ (k + 1) = x := by
      intro x c s hc hs
      rw [Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt (hlt c s hc hs), Nat.add_zero]
    have hdiv : ∀ x c s, s < 2 ^ k → (2 ^ (k + 1) * x + (2 ^ k * c + s)) / 2 ^ k = 2 * x + c := by
      intro x c s hs
      rw [Nat.pow_succ, Nat.mul_comm (2 ^ k) 2]
      exact div_split hP hs
    rw [hdiv1 q b r hb hr, hdiv1 q' b' r' hb' hr'] at h
    subst h
    have hsub : ∀ m, m / 2 ^ k = 2 * q + b ∨ m / 2 ^ k = 2 * q + (1 - b) → f m = f' m := by
      intro m hm
      apply hf
      rw [hdiv1 q b r hb hr, Nat.pow_succ, ← Nat.div_div_eq_div_mul]
      rcases hm with hm | hm <;> rw [hm] <;> omega
    simp only [bfly]
    rw [xor_pow_split hb hr, xor_pow_split hb' hr']
    have d0 := hdiv q b r hr
    have d1 := hdiv q (1 - b) r hr
    have d0' := hdiv q b' r' hr'
    have d1' := hdiv q (1 - b') r' hr'
    have sub : ∀ c, (c = b ∨ c = 1 - b) → ∀ m, m / 2 ^ k = (2 ^ (k + 1) * q + (2 ^ k * c + r)) / 2 ^ k → f m = f' m := by
      intro c hc' m hm
      rw [hdiv _ _ _ hr] at hm
      exact hsub m (by rcases hc' with rfl | rfl <;> omega)
    rcases (by omega : b' = b ∨ b' = 1 - b) with hbb | hbb
    · subst hbb
      rw [ih f f' _ (2 ^ (k + 1) * q + (2 ^ k * b' + r')) (by rw [d0, d0']) (sub b' (.inl rfl)),
        ih f f' _ (2 ^ (k + 1) * q + (2 ^ k * (1 - b') + r')) (by rw [d1, d1']) (sub (1 - b') (.inr rfl))]
    · subst hbb
      rw [hc, ih f f' (2 ^ (k + 1) * q + (2 ^ k * (1 - b) + r)) (2 ^ (k + 1) * q + (2 ^ k * (1 - b) + r'))
          (by rw [d1, d0']) (sub (1 - b) (.inr rfl)),
        ih f f' (2 ^ (k + 1) * q + (2 ^ k * b + r)) (2 ^ (k + 1) * q + (2 ^ k * (1 - (1 - b)) + r'))
          (by rw [d0, d1']; omega) (sub b (.inl rfl))]

/-- The class of a row: `H` elements, granules of `V`, `L = 2^s'` lanes, butterfly groups of `S = 2^s` lanes. -/
structure Cls where
  H : Nat
  V : Nat
  L : Nat
  s : Nat
  deriving DecidableEq, Repr

namespace Cls
def G (c : Cls) : Nat := c.H / c.V
/-- Granules of the lane that folds the most (`_spec.py:300-303`). -/
def J (c : Cls) : Nat := (c.G + c.L - 1) / c.L
def S (c : Cls) : Nat := 2 ^ c.s
def groups (c : Cls) : Nat := c.L / c.S
def blocks (c : Cls) : Nat := (c.groups + 31) / 32
def blockLen (c : Cls) : Nat := min c.groups 32
end Cls

/-- Lane `l`'s sum of squares. -/
def laneSum (c : Cls) (l : Nat) : α := laneFold P c.V c.L c.G l c.J

/-- Step 3: the sum of group `q` is the butterfly's value in the group's first lane (every lane of the group holds the
same value, `bfly_block`). -/
def groupSum (c : Cls) (q : Nat) : α := bfly P.add (laneSum P c) c.s (c.S * q)

/-- Step 4: blocks of 32 group sums, each folded in ascending order, then the block sums in ascending order. -/
def blockSum (c : Cls) (b : Nat) : α := chain P (fun k => groupSum P c (32 * b + k)) (c.blockLen - 1)

def ssq (c : Cls) : α := chain P (blockSum P c) (c.blocks - 1)

/-- Element `i` of Y. -/
def yOf (c : Cls) (i : Nat) : α := P.y i (P.rstd (ssq P c))

/-- The amax of granule `g`'s leaves: `fabs` of its first, then `fmax` with each next one (`kernel.py:1304-1308`). -/
def granAmax (V : Nat) (leaf : Nat → α) (g : Nat) : Nat → α
  | 0 => P.fabs (leaf (g * V))
  | n + 1 => P.fmax (granAmax V leaf g n) (P.fabs (leaf (g * V + n + 1)))

/-- The amax of block `β` of `2^lb` granules: the butterfly of its granule amaxes (exact in any order; this is the
kernel's order, `kernel.py:1310-1313`). -/
def blockAmax (c : Cls) (lb β : Nat) : α :=
  bfly P.fmax (fun g => granAmax P c.V (yOf P c) g (c.V - 1)) lb (2 ^ lb * β)

/-! ### `class_for`: the class is a function of the row length and the input's element size -/

def lowbit : Nat → Nat → Nat
  | 0, _ => 1
  | f + 1, n => if n % 2 = 1 then 1 else 2 * lowbit f (n / 2)

def pow2Floor : Nat → Nat → Nat
  | 0, _ => 1
  | f + 1, n => if n < 2 then 1 else 2 * pow2Floor f (n / 2)

def pow2Ceil : Nat → Nat → Nat
  | 0, _ => 1
  | f + 1, n => if n ≤ 1 then 1 else 2 * pow2Ceil f ((n + 1) / 2)

/-- `class_for(hidden, dtype)` (`_spec.py:336-340`) for an element of `eb` bytes: `(V, L)`. -/
def classOf (H eb : Nat) : Nat × Nat :=
  let V := min (lowbit 40 H) (16 / eb)
  let G := H / V
  let perLane := 4 * 16 / eb
  let L := min (pow2Floor 40 G) (max 32 (min 1024 (pow2Floor 40 (max 1 (H / perLane)))))
  (V, max L (pow2Ceil 40 ((G + 64 / V - 1) / (64 / V))))

end BIRmsNorm
