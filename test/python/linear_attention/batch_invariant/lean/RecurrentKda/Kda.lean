-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
--
-- Adapted from FlashInfer's flashinfer/batch_invariant/lean/BIKernels/Kda.lean (2cc98cb7b).

/-!
# KDA: the class `kda.bf16.c16` and the replay decode

Mirrors `cudnn/linear_attention/batch_invariant/kda/spec.py` (the arithmetic) and `pool.py` (the decode step).
A chunk step `step : S → List R → S × List R` takes the state at a chunk boundary and a chunk's rows (at most 16)
to the state after them and their output rows. Under causality of `step`, `decode_eq_prefill` proves that replay
decode at any token position `p` equals prefill row `p`, `pool_eq_stateAfter` proves the pool's 16-row commit rule
carries the exact prefill boundary states, and `verifySaved_covers` proves the speculative verify record retains
every cached open-chunk row overwritten across a boundary.
-/
namespace BIK.Kda

universe u v
variable {S : Type u} {R : Type v}

def takeN : Nat → List R → List R
  | 0, _ => []
  | _+1, [] => []
  | n+1, x :: xs => x :: takeN n xs

def dropN : Nat → List R → List R
  | 0, xs => xs
  | _+1, [] => []
  | n+1, _ :: xs => dropN n xs

def nth : List R → Nat → Option R
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: xs, n+1 => nth xs n

theorem takeN_takeN : ∀ (n m : Nat) (xs : List R), n ≤ m → takeN n (takeN m xs) = takeN n xs
  | 0, _, _, _ => rfl
  | n+1, 0, _, h => absurd h (by omega)
  | _+1, _+1, [], _ => rfl
  | n+1, m+1, x :: xs, h => by
      simp only [takeN]
      rw [takeN_takeN n m xs (Nat.le_of_succ_le_succ h)]

theorem nth_takeN : ∀ (n i : Nat) (xs : List R), i < n → nth (takeN n xs) i = nth xs i
  | 0, _, _, h => absurd h (by omega)
  | _+1, _, [], _ => by simp only [takeN]
  | _+1, 0, _ :: _, _ => rfl
  | n+1, i+1, _ :: xs, h => by
      simp only [takeN, nth]
      exact nth_takeN n i xs (Nat.lt_of_succ_lt_succ h)

theorem nth_map {α : Type u} {β : Type v} (f : α → β) : ∀ (l : List α) (i : Nat), nth (l.map f) i = (nth l i).map f
  | [], _ => rfl
  | _ :: _, 0 => rfl
  | _ :: l, i+1 => nth_map f l i

def boundary (p : Nat) : Nat := 16 * (p / 16)
def historyLen (p : Nat) : Nat := p % 16
def commits (count : Nat) : Bool := count + 1 == 16
def nextCount (count : Nat) : Nat := (count + 1) % 16

theorem boundary_add_historyLen (p : Nat) : boundary p + historyLen p = p := by
  unfold boundary historyLen; omega

theorem historyLen_lt (p : Nat) : historyLen p < 16 := by
  unfold historyLen; omega

theorem commits_iff (count : Nat) : commits count = true ↔ count + 1 = 16 := by
  simp [commits]

theorem nextCount_of_commit (count : Nat) (h : commits count = true) : nextCount count = 0 := by
  have := (commits_iff count).mp h
  unfold nextCount; omega

def chunkOf (xs : List R) (k : Nat) : List R := takeN 16 (dropN (16 * k) xs)

def stateAfter (step : S → List R → S × List R) (s0 : S) (xs : List R) : Nat → S
  | 0 => s0
  | k+1 => (step (stateAfter step s0 xs k) (chunkOf xs k)).1

def prefillRow (step : S → List R → S × List R) (s0 : S) (xs : List R) (p : Nat) : Option R :=
  nth (step (stateAfter step s0 xs (p / 16)) (chunkOf xs (p / 16))).2 (p % 16)

def decodeRow (step : S → List R → S × List R) (s0 : S) (xs : List R) (p : Nat) : Option R :=
  nth (step (stateAfter step s0 xs (p / 16)) (takeN (p % 16 + 1) (dropN (16 * (p / 16)) xs))).2 (p % 16)

theorem decode_eq_prefill (step : S → List R → S × List R)
    (hcausal : ∀ (s : S) (c : List R) (n : Nat), (step s (takeN n c)).2 = takeN n (step s c).2)
    (s0 : S) (xs : List R) (p : Nat) : decodeRow step s0 xs p = prefillRow step s0 xs p := by
  unfold decodeRow prefillRow chunkOf
  rw [← takeN_takeN (p % 16 + 1) 16 (dropN (16 * (p / 16)) xs) (by omega), hcausal,
    nth_takeN (p % 16 + 1) (p % 16) _ (by omega)]

def poolState (step : S → List R → S × List R) (s0 : S) (xs : List R) : Nat → S
  | 0 => s0
  | p+1 => if (p + 1) % 16 = 0 then (step (poolState step s0 xs p) (chunkOf xs (p / 16))).1 else poolState step s0 xs p

theorem pool_eq_stateAfter (step : S → List R → S × List R) (s0 : S) (xs : List R) :
    ∀ p, poolState step s0 xs p = stateAfter step s0 xs (p / 16)
  | 0 => by simp [poolState, stateAfter]
  | p+1 => by
      unfold poolState
      split
      · rename_i h
        have h2 : (p + 1) / 16 = p / 16 + 1 := by omega
        rw [h2, pool_eq_stateAfter step s0 xs p]
        simp only [stateAfter]
      · rename_i h
        have h2 : (p + 1) / 16 = p / 16 := by omega
        rw [h2, pool_eq_stateAfter step s0 xs p]

def countAfter (count n : Nat) : Nat := (count + n) % 16
def commitsIn (count n : Nat) : Nat := (count + n) / 16
def verifySaved (count n : Nat) : Nat := if count + n < 16 then 0 else min count (count + n - 16) + 1

theorem countAfter_zero (count : Nat) (h : count < 16) : countAfter count 0 = count := by
  unfold countAfter; omega

theorem countAfter_succ (count n : Nat) : countAfter count (n + 1) = nextCount (countAfter count n) := by
  unfold countAfter nextCount; omega

theorem commitsIn_inside (count n : Nat) (h : count + n < 16) : commitsIn count n = 0 := by
  unfold commitsIn; omega

theorem verifySaved_inside (count n : Nat) (h : count + n < 16) : verifySaved count n = 0 := by
  simp [verifySaved, h]

theorem verifySaved_covers (count n j : Nat) (hcross : 16 ≤ count + n)
    (hj : j < count) (hover : j < count + n - 16) : j + 1 < verifySaved count n + 1 := by
  have hnot : ¬ (count + n < 16) := by omega
  simp only [verifySaved, hnot, if_false]
  have : j < min count (count + n - 16) := by
    rw [Nat.lt_min]; exact ⟨hj, hover⟩
  omega

theorem settled_pool_eq_stateAfter (step : S → List R → S × List R) (s0 : S) (xs : List R) (p a : Nat) :
    poolState step s0 xs (p + a) = stateAfter step s0 xs ((p + a) / 16) :=
  pool_eq_stateAfter step s0 xs (p + a)

def batch (step : S → List R → S × List R) (seqs : List (S × List R)) (p : Nat) : List (Option R) :=
  seqs.map (fun sq => prefillRow step sq.1 sq.2 p)

theorem batch_term (step : S → List R → S × List R) (seqs : List (S × List R)) (p i : Nat) :
    nth (batch step seqs p) i = (nth seqs i).map (fun sq => prefillRow step sq.1 sq.2 p) :=
  nth_map _ seqs i

end BIK.Kda
