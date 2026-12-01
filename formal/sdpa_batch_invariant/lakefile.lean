-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
import Lake
open Lake DSL

package sdpaBI

@[default_target]
lean_lib SdpaBI

lean_exe axioms where
  root := `Axioms
  supportInterpreter := true
