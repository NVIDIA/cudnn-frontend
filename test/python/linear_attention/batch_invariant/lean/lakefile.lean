-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0

import Lake
open Lake DSL

package «recurrent-kda» where
  weakLeanArgs := #["--tstack=65536"]

@[default_target]
lean_lib RecurrentKda
