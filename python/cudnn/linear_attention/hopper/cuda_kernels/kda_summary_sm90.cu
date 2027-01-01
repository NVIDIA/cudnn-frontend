// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>

// Strides are in elements, right-aligned to four axes. Each CTA stages 16
// tokens of keys and decay factors. The wide packed forward also stages V,
// so the four rows per lane can share keys without issuing per-row global loads.
#define PORT(type, name) type *name, long long name##0, long long name##1, long long name##2, long long name##3
#define ARG(name) name, name##0, name##1, name##2, name##3
#define PORTS                                                                                                       \
    PORT(const __nv_bfloat16, q), PORT(const __nv_bfloat16, k), PORT(const __nv_bfloat16, v), PORT(const float, g), \
        PORT(const float, beta), PORT(const void, cu), PORT(const float, seed), PORT(float, state),                 \
        PORT(float, transition), int heads, int cu64, float scale
#define ARGS \
    ARG(q), ARG(k), ARG(v), ARG(g), ARG(beta), ARG(cu), ARG(seed), ARG(state), ARG(transition), heads, cu64, scale

template <bool Backward, bool PackedUnseeded = false, bool Wide = false>
__device__ void
summary(PORTS) {
    if constexpr (PackedUnseeded) {
        q1 = k1 = v1 = g1 = 128LL * heads;
        q2 = k2 = v2 = g2 = 128;
        beta2             = heads;
        beta3             = 1;
        seed              = nullptr;
    }
    static_assert(!Wide || (PackedUnseeded && !Backward));
    constexpr int Threads   = Wide ? 256 : 512;
    constexpr int Width     = Wide ? 8 : 32;
    constexpr int Rows      = Wide ? 4 : 1;
    constexpr int Parts     = 32 / Width;
    constexpr int BlockRows = Threads / Width * Rows;
    static_assert(128 % BlockRows == 0);
    const int groups = ((PackedUnseeded || transition) ? 256 : 128) / BlockRows;
    const int lane   = threadIdx.x % Width;
    const int row    = blockIdx.x % groups * BlockRows + threadIdx.x / Width * Rows;
    const int head = blockIdx.x / groups % heads, seq = blockIdx.x / (groups * heads);
    // In the wide layout each lane emulates lanes l, l+8, l+16 and l+24.
    // Keep the original four FP32 FMAs per emulated lane in their original order.
    auto column = [=](int j) { return lane + (j / 4) * Width + (j % 4) * 32; };
    // A CTA never straddles the H/M boundary, so Q and V staging is uniform.
    const bool is_transition = row >= 128;
    const int output_row     = row % 128;
    const long long begin =
        cu64 ? static_cast<const long long *>(cu)[seq * cu3] : static_cast<const int *>(cu)[seq * cu3];
    const long long end =
        cu64 ? static_cast<const long long *>(cu)[(seq + 1) * cu3] : static_cast<const int *>(cu)[(seq + 1) * cu3];
    __shared__ float sk[16][128], sd[16][128], sq[Backward ? 16 : 1][128], sb[16];
    __shared__ bool near[16][128];
    __shared__ float sv[Wide ? 16 : 1][128];
    float s[Rows][Parts * 4];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int j = 0; j < Parts * 4; ++j) {
            int d   = column(j);
            s[r][j] = is_transition ? float(output_row + r == d)
                                    : (seed ? seed[seq * seed0 + head * seed1 + (row + r) * seed2 + d] : 0);
        }
    }
    for (long long pos = 0; pos < end - begin; pos += 16) {
        int count = int(min(16LL, end - begin - pos));
        for (int index = threadIdx.x; index < count * 128; index += Threads) {
            int i = index / 128, d = index % 128;
            long long t = Backward ? end - 1 - pos - i : begin + pos + i;
            float gd    = g[t * g1 + head * g2 + d];
            // Preserve weak-decay accuracy: update with expm1(g) and one FMA,
            // rather than repeatedly multiplying a rounded near-one exp(g).
            near[i][d] = fabsf(gd) < 0.5f;
            sd[i][d]   = near[i][d] ? expm1f(gd) : expf(gd);
            sk[i][d]   = __bfloat162float(k[t * k1 + head * k2 + d]);
            if (Wide && !is_transition) sv[i][d] = __bfloat162float(v[t * v1 + head * v2 + d]);
            if (Backward && !is_transition) sq[i][d] = scale * __bfloat162float(q[t * q1 + head * q2 + d]);
        }
        if (threadIdx.x < count) {
            long long t     = Backward ? end - 1 - pos - threadIdx.x : begin + pos + threadIdx.x;
            sb[threadIdx.x] = beta[t * beta2 + head * beta3];
        }
        // CTA generic stores -> generic readers: publish the complete tile.
        __syncthreads();
        for (int i = 0; i < count; ++i) {
            long long t = Backward ? end - 1 - pos - i : begin + pos + i;
            float value[Rows], dot[Parts][Rows] = {};
#pragma unroll
            for (int r = 0; r < Rows; ++r)
                value[r] =
                    is_transition ? 0 : (Wide ? sv[i][row + r] : __bfloat162float(v[t * v1 + head * v2 + row + r]));
#pragma unroll
            for (int j = 0; j < Parts * 4; ++j) {
                int d = column(j);
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    float &x = s[r][j];
                    if constexpr (Backward) {
                        if (!is_transition) x = fmaf(value[r], sq[i][d], x);
                    } else {
                        x = near[i][d] ? fmaf(x, sd[i][d], x) : x * sd[i][d];
                    }
                    dot[j / 4][r] = fmaf(x, sk[i][d], dot[j / 4][r]);
                }
            }
            // Fold XOR distances 16 and 8 locally for an eight-lane row.
            // The remaining shuffles stay within the row's lane group.
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if constexpr (Wide) dot[0][r] = (dot[0][r] + dot[2][r]) + (dot[1][r] + dot[3][r]);
            }
#pragma unroll
            for (int delta = Width / 2; delta; delta >>= 1) {
#pragma unroll
                for (int r = 0; r < Rows; ++r) dot[0][r] += __shfl_xor_sync(0xffffffff, dot[0][r], delta);
            }
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float update = sb[i] * (Backward ? -dot[0][r] : value[r] - dot[0][r]);
#pragma unroll
                for (int j = 0; j < Parts * 4; ++j) {
                    int d    = column(j);
                    float &x = s[r][j];
                    x        = fmaf(update, sk[i][d], x);
                    if constexpr (Backward) x = near[i][d] ? fmaf(x, sd[i][d], x) : x * sd[i][d];
                }
            }
        }
        // All readers, including the partial tail, finish before tile reuse.
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int j = 0; j < Parts * 4; ++j) {
            int d = column(j);
            if (is_transition)
                transition[seq * transition0 + head * transition1 + (output_row + r) * transition2 + d] = s[r][j];
            else
                state[seq * state0 + head * state1 + (row + r) * state2 + d] = s[r][j];
        }
    }
}

extern "C" __global__ void
cudnn_kda_summary_fwd(PORTS) {
    summary<false>(ARGS);
}
extern "C" __global__ void
cudnn_kda_summary_bwd(PORTS) {
    summary<true>(ARGS);
}
extern "C" __global__ void
cudnn_kda_summary_fwd_packed(PORTS) {
    summary<false, true>(ARGS);
}
extern "C" __global__ void
cudnn_kda_summary_fwd_packed_wide(PORTS) {
    summary<false, true, true>(ARGS);
}
extern "C" __global__ void
cudnn_kda_summary_bwd_packed(PORTS) {
    summary<true, true>(ARGS);
}
