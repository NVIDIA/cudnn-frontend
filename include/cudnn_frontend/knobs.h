/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

namespace cudnn_frontend {

// The one knob vocabulary every plan in the ranked list speaks, backend and
// frontend (python) engines alike: an autotune result is ``(engine_id, knobs)``
// with knobs keyed by this enum, so the integer values are a persisted contract.
//
//  * ``0 .. FRONTEND_KNOB_TYPE_BASE-1`` mirror ``cudnnBackendKnobType_t`` (mapped
//    by the two converters below; the numbers need not match the backend's).
//  * ``FRONTEND_KNOB_TYPE_BASE ..`` are frontend-only knobs, for tuning axes the
//    backend has no word for. They never reach the backend
//    (``convert_to_backend_knob_type`` refuses them).
//
// Both bands are APPEND-ONLY: never insert, renumber, or reuse a value.
enum class KnobType_t : int64_t {
    NOT_SET = 0,

    SWIZZLE               = 1,
    TILE_SIZE             = 2,
    EDGE                  = 3,
    MULTIPLY              = 4,
    SPLIT_K_BUF           = 5,
    TILEK                 = 6,
    STAGES                = 7,
    REDUCTION_MODE        = 8,
    SPLIT_K_SLC           = 9,
    IDX_MODE              = 10,
    SPECFILT              = 11,
    KERNEL_CFG            = 12,
    WORKSPACE             = 13,
    TILE_CGA_M            = 14,
    TILE_CGA_N            = 15,
    BLOCK_SIZE            = 16,
    OCCUPANCY             = 17,
    ARRAY_SIZE_PER_THREAD = 18,
    SPLIT_COLS            = 19,
    TILE_ROWS             = 20,
    TILE_COLS             = 21,
    LOAD_SIZE             = 22,
    CTA_COUNT             = 23,
    STREAM_K              = 24,
    SPLIT_P_SLC           = 25,
    TILE_M                = 26,
    TILE_N                = 27,
    WARP_SPEC_CFG         = 28,
    SWAP_AB               = 29,
    INPUT_TMA_ENABLE      = 30,
    OUTPUT_TMA_ENABLE     = 31,
    TILE_CGA              = 32,
    FULL_PRECISION_MATH   = 33,

    // Deprecated backend knobs remain valid in offered and restored plans.
    SPLIT_K          = 34,
    USE_TEX          = 35,
    KBLOCK           = 36,
    LDGA             = 37,
    LDGB             = 38,
    CHUNK_K          = 39,
    SPLIT_H          = 40,
    WINO_TILE        = 41,
    CTA_SPLIT_K_MODE = 42,
    SLICED           = 43,
    SPLIT_RS         = 44,
    SINGLEBUFFER     = 45,
    LDGC             = 46,
    NUM_C_PER_BLOCK  = 47,

    // ---- frontend-only band -------------------------------------------------
    // Tile-scheduler policy (an engine-declared enumeration, e.g. natural /
    // LPT / LPT-L2 for the FROST SDPA engines).
    SCHED_POLICY = 1000,
    // Pack the query heads of a GQA/MQA group into one tile (0/1).
    PACK_GQA = 1001,
    // Number of KV chunks each Q tile is split across, recombined afterwards;
    // 1 = off. The backend's counterpart is the on/off STREAM_K mode, a
    // different mechanism, hence a distinct knob.
    SPLIT_KV = 1002,
    // ---- tile geometry axes the backend has no word for (FROST GEMM tiles;
    // together with TILE_M/TILE_N/TILEK/TILE_CGA_M/TILE_CGA_N/SPLIT_K_SLC/SWAP_AB
    // they name one TileConfig exactly) ---------------------------------------
    // Kernel template family as its SM number (100 -> "sm100").
    PIPELINE_ARCH = 1003,
    // MMA-instruction tile M / N (elements) and K (BYTES, like TILEK here).
    MMA_TILE_M = 1004,
    MMA_TILE_N = 1005,
    MMA_TILE_K = 1006,
    // CTAs cooperating on one MMA tile (1 or 2); distinct from the cluster
    // shape (TILE_CGA_M/N), which may be wider than the pair.
    CTA_GROUP = 1007,
    // Warp grid over the CTA tile for warp-scoped MMA families (sm120).
    WARPS_M = 1008,
    WARPS_N = 1009,
    // Reduce all SPLIT_K_SLC (GEMM) or SPLIT_KV (SDPA) partials inside one CTA
    // cluster (0/1).
    CLUSTER_K_REDUCE = 1010,
    // Run each absolute KV chunk of a batch-invariant SDPA row in its own CTA and fold the chunks with the ordered
    // fixup (1), or fold every chunk in the row's own CTA (0). The same bits either way.
    KV_CHUNK_SPLIT = 1011,
    // The engine chooses the SPLIT_KV count at execute from the live sizes (1); SPLIT_KV then only marks the
    // split path. 0 (or absent): SPLIT_KV is the count, as recorded.
    SPLIT_KV_RUNTIME = 1012,
    // Where a narrower activation is widened to the MMA's input type: 0 a cast pass into the workspace, 1 converter
    // warps into shared memory, 2 converter warps into tensor memory. The same bits either way.
    A_WIDEN = 1013,
    // Knobs are performance-only: a plan must compute the same function
    // whichever knob values it runs with, so an autotuner may pick any of
    // them. Anything that changes numerics (e.g. a reduced-precision softmax
    // accumulator) is a graph attribute / numerical note, never a knob.
};

// First value of the frontend-only band; everything below mirrors the backend.
constexpr int64_t FRONTEND_KNOB_TYPE_BASE = 1000;

inline constexpr bool
is_frontend_knob_type(KnobType_t const knob_type) {
    return static_cast<int64_t>(knob_type) >= FRONTEND_KNOB_TYPE_BASE;
}

// The persisted values: a renumbering here silently re-targets every stored
// (engine_id, knobs) record downstream.
static_assert(static_cast<int64_t>(KnobType_t::TILE_CGA) == 32, "backend-mirror knob values are append-only");
static_assert(static_cast<int64_t>(KnobType_t::FULL_PRECISION_MATH) == 33,
              "backend-mirror knob values are append-only");
static_assert(static_cast<int64_t>(KnobType_t::NUM_C_PER_BLOCK) == 47, "backend-mirror knob values are append-only");
static_assert(static_cast<int64_t>(KnobType_t::SCHED_POLICY) == FRONTEND_KNOB_TYPE_BASE,
              "frontend-only knobs start at FRONTEND_KNOB_TYPE_BASE");

class Knob {
   public:
    KnobType_t type  = KnobType_t::NOT_SET;
    int64_t maxValue = 0;
    int64_t minValue = 0;
    int64_t stride   = 0;

    Knob(KnobType_t type, int64_t max, int64_t min, int64_t str)
        : type(type), maxValue(max), minValue(min), stride(str) {}
};

static inline cudnnStatus_t
convert_to_backend_knob_type(KnobType_t const knob_type, cudnnBackendKnobType_t& cudnn_knob_type) {
    // Frontend-only knobs have no backend counterpart by construction; a caller
    // handing one to a backend engine gets a loud NOT_SUPPORTED, never a
    // silently mis-mapped knob.
    if (is_frontend_knob_type(knob_type)) {
        return cudnnStatus_t::CUDNN_STATUS_NOT_SUPPORTED;
    }
    switch (knob_type) {
        // Stable legacy identities avoid deprecated-enum warnings under -Werror.
        case KnobType_t::SPLIT_K:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(0);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::USE_TEX:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(3);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::KBLOCK:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(5);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::LDGA:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(6);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::LDGB:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(7);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::CHUNK_K:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(8);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::SPLIT_H:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(9);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::WINO_TILE:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(10);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::CTA_SPLIT_K_MODE:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(16);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::SLICED:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(19);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::SPLIT_RS:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(20);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::SINGLEBUFFER:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(21);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::LDGC:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(22);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::NUM_C_PER_BLOCK:
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(32);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;

        case KnobType_t::SWIZZLE:
            cudnn_knob_type = CUDNN_KNOB_TYPE_SWIZZLE;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::TILE_SIZE:
            cudnn_knob_type = CUDNN_KNOB_TYPE_TILE_SIZE;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::EDGE:
            cudnn_knob_type = CUDNN_KNOB_TYPE_EDGE;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::MULTIPLY:
            cudnn_knob_type = CUDNN_KNOB_TYPE_MULTIPLY;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::SPLIT_K_BUF:
            cudnn_knob_type = CUDNN_KNOB_TYPE_SPLIT_K_BUF;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::TILEK:
            cudnn_knob_type = CUDNN_KNOB_TYPE_TILEK;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::STAGES:
            cudnn_knob_type = CUDNN_KNOB_TYPE_STAGES;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::REDUCTION_MODE:
            cudnn_knob_type = CUDNN_KNOB_TYPE_REDUCTION_MODE;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::SPLIT_K_SLC:
            cudnn_knob_type = CUDNN_KNOB_TYPE_SPLIT_K_SLC;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::IDX_MODE:
            cudnn_knob_type = CUDNN_KNOB_TYPE_IDX_MODE;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::SPECFILT:
            cudnn_knob_type = CUDNN_KNOB_TYPE_SPECFILT;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::KERNEL_CFG:
            cudnn_knob_type = CUDNN_KNOB_TYPE_KERNEL_CFG;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::WORKSPACE:
            cudnn_knob_type = CUDNN_KNOB_TYPE_WORKSPACE;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
#if (CUDNN_VERSION >= 8600)
        case KnobType_t::TILE_CGA_M:
            cudnn_knob_type = CUDNN_KNOB_TYPE_TILE_CGA_M;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::TILE_CGA_N:
            cudnn_knob_type = CUDNN_KNOB_TYPE_TILE_CGA_N;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
#endif
#if (CUDNN_VERSION >= 8800)
        case KnobType_t::BLOCK_SIZE:
            cudnn_knob_type = CUDNN_KNOB_TYPE_BLOCK_SIZE;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
#endif
#if (CUDNN_VERSION >= 8900)
        case KnobType_t::OCCUPANCY:
            cudnn_knob_type = CUDNN_KNOB_TYPE_OCCUPANCY;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::ARRAY_SIZE_PER_THREAD:
            cudnn_knob_type = CUDNN_KNOB_TYPE_ARRAY_SIZE_PER_THREAD;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
#endif
#if (CUDNN_VERSION >= 8905)
        case KnobType_t::SPLIT_COLS:
            cudnn_knob_type = CUDNN_KNOB_TYPE_SPLIT_COLS;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::TILE_ROWS:
            cudnn_knob_type = CUDNN_KNOB_TYPE_TILE_ROWS;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::TILE_COLS:
            cudnn_knob_type = CUDNN_KNOB_TYPE_TILE_COLS;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::LOAD_SIZE:
            cudnn_knob_type = CUDNN_KNOB_TYPE_LOAD_SIZE;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
#endif
#if (CUDNN_VERSION >= 90700)
        case KnobType_t::CTA_COUNT:
            cudnn_knob_type = CUDNN_KNOB_TYPE_CTA_COUNT;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::STREAM_K:
            cudnn_knob_type = CUDNN_KNOB_TYPE_STREAM_K;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::SPLIT_P_SLC:
            cudnn_knob_type = CUDNN_KNOB_TYPE_SPLIT_P_SLC;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::TILE_M:
            cudnn_knob_type = CUDNN_KNOB_TYPE_TILE_M;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::TILE_N:
            cudnn_knob_type = CUDNN_KNOB_TYPE_TILE_N;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::WARP_SPEC_CFG:
            cudnn_knob_type = CUDNN_KNOB_TYPE_WARP_SPEC_CFG;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
#endif
#if (CUDNN_VERSION >= 91800)
        case KnobType_t::SWAP_AB:
            cudnn_knob_type = CUDNN_KNOB_TYPE_SWAP_AB;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
#endif
#if (CUDNN_VERSION >= 92200)
        case KnobType_t::INPUT_TMA_ENABLE:
            cudnn_knob_type = CUDNN_KNOB_TYPE_INPUT_TMA_ENABLE;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::OUTPUT_TMA_ENABLE:
            cudnn_knob_type = CUDNN_KNOB_TYPE_OUTPUT_TMA_ENABLE;
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
#endif
        case KnobType_t::TILE_CGA:
            // Deprecated in the backend enum but still reported by some engines'
            // knob queries; the numeric value avoids the deprecation warning.
            cudnn_knob_type = (cudnnBackendKnobType_t)26;  // CUDNN_KNOB_TYPE_TILE_CGA
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
        case KnobType_t::FULL_PRECISION_MATH:
            // A newer runtime can materialize this default in a restored plan
            // even when FE was built against headers predating the knob.
            cudnn_knob_type = static_cast<cudnnBackendKnobType_t>(46);
            return cudnnStatus_t::CUDNN_STATUS_SUCCESS;
#ifndef NO_DEFAULT_IN_SWITCH
        default:
            return cudnnStatus_t::CUDNN_STATUS_INVALID_VALUE;
#endif
    }
    return cudnnStatus_t::CUDNN_STATUS_INVALID_VALUE;
}

inline KnobType_t
convert_from_backend_knob_type(cudnnBackendKnobType_t cudnn_knob_type) {
    // Use the stable backend value so older-header builds preserve the record.
    // Checking before the switch also avoids an out-of-enum case warning when
    // that header's CUDNN_KNOB_TYPE_COUNTS precedes this value.
    if (static_cast<int64_t>(cudnn_knob_type) == 46) {
        return KnobType_t::FULL_PRECISION_MATH;
    }
    switch (cudnn_knob_type) {
        // Deprecation does not remove these identities from runtime plans.
        case static_cast<cudnnBackendKnobType_t>(0):
            return KnobType_t::SPLIT_K;
        case static_cast<cudnnBackendKnobType_t>(3):
            return KnobType_t::USE_TEX;
        case static_cast<cudnnBackendKnobType_t>(5):
            return KnobType_t::KBLOCK;
        case static_cast<cudnnBackendKnobType_t>(6):
            return KnobType_t::LDGA;
        case static_cast<cudnnBackendKnobType_t>(7):
            return KnobType_t::LDGB;
        case static_cast<cudnnBackendKnobType_t>(8):
            return KnobType_t::CHUNK_K;
        case static_cast<cudnnBackendKnobType_t>(9):
            return KnobType_t::SPLIT_H;
        case static_cast<cudnnBackendKnobType_t>(10):
            return KnobType_t::WINO_TILE;
        case static_cast<cudnnBackendKnobType_t>(16):
            return KnobType_t::CTA_SPLIT_K_MODE;
        case static_cast<cudnnBackendKnobType_t>(19):
            return KnobType_t::SLICED;
        case static_cast<cudnnBackendKnobType_t>(20):
            return KnobType_t::SPLIT_RS;
        case static_cast<cudnnBackendKnobType_t>(21):
            return KnobType_t::SINGLEBUFFER;
        case static_cast<cudnnBackendKnobType_t>(22):
            return KnobType_t::LDGC;
        case static_cast<cudnnBackendKnobType_t>(32):
            return KnobType_t::NUM_C_PER_BLOCK;

        case CUDNN_KNOB_TYPE_SWIZZLE:
            return KnobType_t::SWIZZLE;
        case CUDNN_KNOB_TYPE_TILE_SIZE:
            return KnobType_t::TILE_SIZE;
        case CUDNN_KNOB_TYPE_EDGE:
            return KnobType_t::EDGE;
        case CUDNN_KNOB_TYPE_MULTIPLY:
            return KnobType_t::MULTIPLY;
        case CUDNN_KNOB_TYPE_SPLIT_K_BUF:
            return KnobType_t::SPLIT_K_BUF;
        case CUDNN_KNOB_TYPE_TILEK:
            return KnobType_t::TILEK;
        case CUDNN_KNOB_TYPE_STAGES:
            return KnobType_t::STAGES;
        case CUDNN_KNOB_TYPE_REDUCTION_MODE:
            return KnobType_t::REDUCTION_MODE;
        case CUDNN_KNOB_TYPE_SPLIT_K_SLC:
            return KnobType_t::SPLIT_K_SLC;
        case CUDNN_KNOB_TYPE_IDX_MODE:
            return KnobType_t::IDX_MODE;
        case CUDNN_KNOB_TYPE_SPECFILT:
            return KnobType_t::SPECFILT;
        case CUDNN_KNOB_TYPE_KERNEL_CFG:
            return KnobType_t::KERNEL_CFG;
        case CUDNN_KNOB_TYPE_WORKSPACE:
            return KnobType_t::WORKSPACE;
#if (CUDNN_VERSION >= 8600)
        case CUDNN_KNOB_TYPE_TILE_CGA_M:
            return KnobType_t::TILE_CGA_M;
        case CUDNN_KNOB_TYPE_TILE_CGA_N:
            return KnobType_t::TILE_CGA_N;
#endif
#if (CUDNN_VERSION >= 8800)
        case CUDNN_KNOB_TYPE_BLOCK_SIZE:
            return KnobType_t::BLOCK_SIZE;
#endif
#if (CUDNN_VERSION >= 8900)
        case CUDNN_KNOB_TYPE_OCCUPANCY:
            return KnobType_t::OCCUPANCY;
        case CUDNN_KNOB_TYPE_ARRAY_SIZE_PER_THREAD:
            return KnobType_t::ARRAY_SIZE_PER_THREAD;
#endif
#if (CUDNN_VERSION >= 8905)
        case CUDNN_KNOB_TYPE_SPLIT_COLS:
            return KnobType_t::SPLIT_COLS;
        case CUDNN_KNOB_TYPE_TILE_ROWS:
            return KnobType_t::TILE_ROWS;
        case CUDNN_KNOB_TYPE_TILE_COLS:
            return KnobType_t::TILE_COLS;
        case CUDNN_KNOB_TYPE_LOAD_SIZE:
            return KnobType_t::LOAD_SIZE;
#endif
#if (CUDNN_VERSION >= 90700)
        case CUDNN_KNOB_TYPE_CTA_COUNT:
            return KnobType_t::CTA_COUNT;
        case CUDNN_KNOB_TYPE_STREAM_K:
            return KnobType_t::STREAM_K;
        case CUDNN_KNOB_TYPE_SPLIT_P_SLC:
            return KnobType_t::SPLIT_P_SLC;
        case CUDNN_KNOB_TYPE_TILE_M:
            return KnobType_t::TILE_M;
        case CUDNN_KNOB_TYPE_TILE_N:
            return KnobType_t::TILE_N;
        case CUDNN_KNOB_TYPE_WARP_SPEC_CFG:
            return KnobType_t::WARP_SPEC_CFG;
#endif
#if (CUDNN_VERSION >= 91800)
        case CUDNN_KNOB_TYPE_SWAP_AB:
            return KnobType_t::SWAP_AB;
#endif
#if (CUDNN_VERSION >= 92200)
        case CUDNN_KNOB_TYPE_INPUT_TMA_ENABLE:
            return KnobType_t::INPUT_TMA_ENABLE;
        case CUDNN_KNOB_TYPE_OUTPUT_TMA_ENABLE:
            return KnobType_t::OUTPUT_TMA_ENABLE;
#endif
        case 26:  // CUDNN_KNOB_TYPE_TILE_CGA (deprecated)
            return KnobType_t::TILE_CGA;
        default:
            return KnobType_t::NOT_SET;
    }
}

}  // namespace cudnn_frontend
