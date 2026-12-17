-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

/-! Lane-index arithmetic of a `shfl.sync.bfly`: an offset below `2^k` flips only bits below `k`, and flipping bit `k`
moves a lane to the other half of its aligned block of `2^(k+1)`. -/

namespace BIRmsNorm

theorem xor_low (a : Nat) {t o k : Nat} (ht : t < 2 ^ k) (ho : o < 2 ^ k) :
    (2 ^ k * a + t) ^^^ o = 2 ^ k * a + (t ^^^ o) := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [Nat.testBit_xor, Nat.testBit_mul_pow_two_add a ht, Nat.testBit_mul_pow_two_add a (Nat.xor_lt_two_pow ht ho),
    Nat.testBit_xor]
  by_cases hj : j < k
  · simp [hj]
  · simp only [hj, if_false]
    have : o < 2 ^ j := Nat.lt_of_lt_of_le ho (Nat.pow_le_pow_right (by decide) (by omega))
    rw [Nat.testBit_lt_two_pow this]
    simp

theorem xor_pow_lo {r k : Nat} (hr : r < 2 ^ k) : r ^^^ 2 ^ k = 2 ^ k * 1 + r := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [Nat.testBit_xor, Nat.testBit_mul_pow_two_add 1 hr, Nat.testBit_two_pow]
  by_cases hj : j < k
  · simp [hj, show k ≠ j by omega]
  · simp only [hj, if_false]
    have : r < 2 ^ j := Nat.lt_of_lt_of_le hr (Nat.pow_le_pow_right (by decide) (by omega))
    rw [Nat.testBit_lt_two_pow this, show (1 : Nat) = 2 ^ 0 from rfl, Nat.testBit_two_pow]
    by_cases hk : k = j
    · subst hk; simp
    · simp [hk]; omega

theorem xor_pow_hi {r k : Nat} (hr : r < 2 ^ k) : (2 ^ k * 1 + r) ^^^ 2 ^ k = r := by
  rw [← xor_pow_lo hr, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-- `l = 2^(k+1) q + 2^k b + r`, `b < 2`, `r < 2^k`. -/
theorem split_bit (l k : Nat) :
    ∃ q b r, b < 2 ∧ r < 2 ^ k ∧ l = 2 ^ (k + 1) * q + (2 ^ k * b + r) := by
  refine ⟨l / 2 ^ (k + 1), l % 2 ^ (k + 1) / 2 ^ k, l % 2 ^ k, ?_, Nat.mod_lt _ (Nat.two_pow_pos k), ?_⟩
  · apply Nat.div_lt_of_lt_mul
    rw [← Nat.pow_succ]
    exact Nat.mod_lt _ (Nat.two_pow_pos _)
  · have h1 := Nat.div_add_mod l (2 ^ (k + 1))
    have h2 := Nat.div_add_mod (l % 2 ^ (k + 1)) (2 ^ k)
    have h3 : l % 2 ^ (k + 1) % 2 ^ k = l % 2 ^ k := by
      rw [Nat.pow_succ, Nat.mod_mul_right_mod]
    omega

theorem div_split {P q b r : Nat} (hP : 0 < P) (hr : r < P) : (2 * P * q + (P * b + r)) / P = 2 * q + b := by
  have : 2 * P * q + (P * b + r) = P * (2 * q + b) + r := by
    rw [Nat.mul_add, Nat.mul_comm 2 P, Nat.mul_assoc]; omega
  rw [this, Nat.mul_add_div hP, Nat.div_eq_of_lt hr, Nat.add_zero]

/-- Flipping bit `k` of `l`: the result's `2^k`-block is the sibling of `l`'s within their common `2^(k+1)`-block. -/
theorem xor_pow_split {q b r k : Nat} (hb : b < 2) (hr : r < 2 ^ k) :
    (2 ^ (k + 1) * q + (2 ^ k * b + r)) ^^^ 2 ^ k = 2 ^ (k + 1) * q + (2 ^ k * (1 - b) + r) := by
  have hlt : 2 ^ k * b + r < 2 ^ (k + 1) := by
    rw [Nat.pow_succ]
    have : b ≤ 1 := by omega
    have := Nat.mul_le_mul_left (2 ^ k) this
    omega
  have hP : 2 ^ k < 2 ^ (k + 1) := Nat.pow_lt_pow_succ (by decide)
  rw [xor_low q hlt hP]
  congr 1
  rcases (by omega : b = 0 ∨ b = 1) with rfl | rfl
  · simp only [Nat.mul_zero, Nat.zero_add, Nat.sub_zero]; exact xor_pow_lo hr
  · simp only [Nat.sub_self, Nat.mul_zero, Nat.zero_add]; exact xor_pow_hi hr

end BIRmsNorm
