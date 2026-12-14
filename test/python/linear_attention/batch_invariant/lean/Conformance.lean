-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
--
-- Adapted from FlashInfer's flashinfer/batch_invariant/lean/KdaMain.lean (2cc98cb7b).

import RecurrentKda

open BIK

def main : IO Unit := do
  for c in kdaCases do
    let p := c.1
    IO.println s!"kda {p} boundary {Kda.boundary p} hist {Kda.historyLen p} commit {Kda.commits (Kda.historyLen p)}"
  for c in kdaCountCases do
    IO.println s!"kdacount {c.1} next {Kda.nextCount c.1}"
  for c in kdaVerifyCases do
    IO.println s!"kdaverify {c.1} rows {c.2.1} after {Kda.countAfter c.1 c.2.1} saved {Kda.verifySaved c.1 c.2.1}"
