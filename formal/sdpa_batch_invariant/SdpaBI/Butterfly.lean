-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
import SdpaBI.Attention

/-!
# The quad butterfly computes the class's row-sum tree

Four lanes of a quad own one row. After its lane-local tree, lane `q` holds `s q` and runs two butterfly rounds,
`v := add(v, shfl_xor(v, 1))` then `v := add(v, shfl_xor(v, 2))` (`online_softmax_bi`). Every lane ends with the class's
tree `add(add(s0, s1), add(s2, s3))` up to the commutativity of `add`, which IEEE round-to-nearest addition has bit for bit;
the GPU tests check the end-to-end bits.
-/
namespace SdpaBI

/-- Equality up to the commutativity of `add`, closed under `add` and transitivity. -/
inductive AddEquiv : ATerm → ATerm → Prop
  | refl (a : ATerm) : AddEquiv a a
  | comm (a b : ATerm) : AddEquiv (.add a b) (.add b a)
  | congr {a a' b b' : ATerm} : AddEquiv a a' → AddEquiv b b' → AddEquiv (.add a b) (.add a' b')
  | trans {a b d : ATerm} : AddEquiv a b → AddEquiv b d → AddEquiv a d

/-- The partner of lane `q` at butterfly offsets 1 and 2 (`q xor 1`, `q xor 2`). -/
def xor1 : Fin 4 → Fin 4
  | ⟨0, _⟩ => 1 | ⟨1, _⟩ => 0 | ⟨2, _⟩ => 3 | ⟨3, _⟩ => 2 | ⟨n + 4, h⟩ => absurd h (by omega)

def xor2 : Fin 4 → Fin 4
  | ⟨0, _⟩ => 2 | ⟨1, _⟩ => 3 | ⟨2, _⟩ => 0 | ⟨3, _⟩ => 1 | ⟨n + 4, h⟩ => absurd h (by omega)

/-- Lane `q`'s value after the two rounds: its own value first, the partner's second, as `add(v, peer)` is issued. -/
def butterfly (s : Fin 4 → ATerm) (q : Fin 4) : ATerm :=
  let round1 (r : Fin 4) : ATerm := .add (s r) (s (xor1 r))
  .add (round1 q) (round1 (xor2 q))

def quadTree (s : Fin 4 → ATerm) : ATerm := .add (.add (s 0) (s 1)) (.add (s 2) (s 3))

theorem butterfly_eq_tree (s : Fin 4 → ATerm) (q : Fin 4) : AddEquiv (butterfly s q) (quadTree s) := by
  match q with
  | ⟨0, _⟩ => exact AddEquiv.refl _
  | ⟨1, _⟩ => exact AddEquiv.congr (AddEquiv.comm _ _) (AddEquiv.comm _ _)
  | ⟨2, _⟩ => exact AddEquiv.comm _ _
  | ⟨3, _⟩ => exact AddEquiv.trans (AddEquiv.comm _ _) (AddEquiv.congr (AddEquiv.comm _ _) (AddEquiv.comm _ _))
  | ⟨n + 4, h⟩ => exact absurd h (by omega)

end SdpaBI
