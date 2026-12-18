// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Kimi Delta Attention (KDA) chunked prefill for Hopper (sm90), single fused
// kernel. Compiled with NVRTC and launched through the driver API, following
// linear_attention/cake/.
//
// Provenance: Kernel Factory campaign ph0w0d6jrh4k91j87a1xgkmn78, solution
// kda_r4_v9 (kernel de6c22b8). Machine-generated; included because it is
// measurably correct and fast, not because it was reviewed line by line.
//
// Verified on H100 80GB HBM3 at the production gate (gate_lower_bound = -5)
// with a non-zero initial_state, geomean over ten shapes: 53.9 us against
// FlashKDA's 438.3 us (8.12x), winning all ten. GPU time is 21.6 us of 23.0 us
// wall at 2048/12/1 under CUPTI -- 1.6-1.8x of the minimum-memory-traffic
// roofline, so it is close to bandwidth-bound. Accuracy 5.0e-03 to 1.0e-02
// against an fp64 oracle, against FlashKDA's own 7.5e-03 to 1.0e-02.
//
// Two edits from the campaign artifact, both mechanical:
//   * the host launcher (kda_launch / kda_workspace_bytes) is removed -- NVRTC
//     compiles device code only, and the launch is reproduced in cuda_host.py;
//   * kda_fused is given C linkage so it can be looked up by plain name;
//   * the two host-only includes are replaced (see below).
// With KDA_FUSED_SCALAR_GATE unset (the default) the device code is equivalent
// to the campaign's but not textually identical: shared lines read the gate
// through an identity wrapper and aliases.
//
// Added since, outside the campaign and written with an AI coding assistant,
// all under #if KDA_FUSED_SCALAR_GATE: the scalar-gate
// build that hopper/gdn_cuda_engine.py runs for Gated DeltaNet. It is NOT
// covered by the campaign verification above; test_gdn_sm90_cuda.py is what
// covers it.

// "kda.cuh" declared only kda_launch/kda_workspace_bytes, both removed above,
// and <cstdint> is a host C++ header NVRTC does not ship. NVRTC gets the two
// fixed-width types this body actually uses directly; nvcc supplied them
// through the <cuda_runtime.h> chain.
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

#include <cuda_bf16.h>
#include <mma.h>

namespace {

using bf16     = __nv_bfloat16;
namespace wmma = nvcuda::wmma;

constexpr int kDim     = 128;
constexpr int kChunk   = 16;
constexpr float kLog2E = 1.4426950408889634f;
// Default query scale, 1/sqrt(128). Now passed in as q_scale so a caller
// with its own scale (FlashInfer forwards one) does not have to be declined;
// kept as the documented default and as the value the launcher falls back to.
constexpr float kQScale = 0.08838834764831845f;
// Seed-truncation budget.  Per chunk the incoming state is attenuated by at
// least max_d exp(sum_t g[t][d]) on every key channel, and the delta-rule
// factors (I - beta_t k_t k_t^T) are non-expansive for the L2-normalised keys
// this op contracts for (eigenvalues 1 and 1-beta with beta in (0,1)), so they
// can only shrink it further -- the bound needs neither the key norms nor beta.
//
// kMixLog2 is how much the dropped state can be amplified on its way to an
// output.  For o it is exactly 1: |sum_k q'[t,k] S[k,v]| <= max_k A_k max|S|
// sum_k |q'[t,k]|, and q is L2-normalised and pre-scaled by 1/sqrt(D), so that
// last sum is at most 1.  sqrt(D) = 2^3.5 covers the state path as well.  The
// old pair (kLogEps -24, kMixLog2 7) demanded 2^-31.5 of attenuation, which the
// steepest heads (exp(A_log) ~ 1.5, where max_d sum_t g only reaches ~ -22)
// miss by a hair -- and one marginal CTA out of 264 costs every other CTA a
// whole extra chunk step, because they all run in the same wave.  Requiring
// 2^-23.5 instead still bounds the discarded output term by 2^-20 * max|S|
// ~ 1e-6, three orders of magnitude under the 2e-3 tolerance, and makes a
// single warm-up chunk sufficient for every head in the shipped gate range.
constexpr float kLogEps  = -20.0f;
constexpr float kMixLog2 = 3.5f;  // sqrt(kDim) entry-mixing allowance
// Padded leading dimensions.  A bf16 tile with ld=128 puts every ldmatrix row
// 256 B apart, i.e. all eight rows of a fragment in the same bank group; NCU
// charged 63% of PREP's shared wavefronts to exactly that.  272 B (ld=136)
// rotates the rows across all 32 banks.  Same idea for the fp32 16x16 tiles,
// where ld=20 floats replaces a 64 B stride that folded onto two banks.
constexpr int kLdA = kDim + 8;  // 136 bf16
constexpr int kPS  = 40;        // fp32 16x16 tiles; 40 words puts the four
                                // row groups of a warp store on disjoint bank octets
constexpr int kLdT = 24;        // bf16 16x16 tile (Tinv)
// Tinv V is kept TOKEN-major with the same padded stride.  PREP writes it
// straight out of the wmma accumulator, two adjacent v channels per 4 B store;
// with ld=136 that lands one lane per bank, where the old [v][token] tile at
// ld=16 was a 96-way conflict and the single most expensive line in the kernel.
constexpr int kLdU = kDim + 8;  // 136 bf16
// q' is published straight out of the gate scan instead of being copied into
// place by a second pass.  The natural GMMA B tile puts consecutive 8-channel
// core-matrix groups 128 elements apart, and a scan thread owning one channel
// PAIR then has all eight of a warp's groups landing on the same four banks --
// an 8-way conflict, which is why the copy existed.  The descriptor's leading
// byte offset may be any multiple of 16, so padding the group stride to 136
// rotates the groups across all 32 banks and the direct store is conflict-free.
constexpr int kQgG   = kDim + 8;  // 136 bf16 per 8-channel group
constexpr int kQgLbo = 2 * kQgG;  // 272 B
// Per-channel inverse decay is unsafe before BF16 actually overflows: leave a
// binade for reciprocal rounding, as in the FROST steep-decay classifier.
constexpr float kSteepLog2Prefix  = -120.0f;
constexpr float kBf16InverseLimit = 1.7014118346e38f;  // 2^127

#define DEV __device__ __forceinline__

DEV uint32_t
smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// GMMA B-operand descriptor for a [K, 64] tile (leading 1024 B, stride 128 B).
DEV uint64_t
gdesc64(const void* p) {
    const uint32_t a = smem_u32(p);
    uint64_t d       = static_cast<uint64_t>((a & 0x3ffffu) >> 4);
    d |= static_cast<uint64_t>(1024u >> 4) << 16;
    d |= static_cast<uint64_t>(128u >> 4) << 32;
    return d;
}
// Same atom, but only two N atoms are present ([K, 16] tile).  LBO is the byte
// distance between core matrices along K, which a tile is free to pad.
template <int LBO = 256>
DEV uint64_t
gdesc16(const void* p) {
    const uint32_t a = smem_u32(p);
    uint64_t d       = static_cast<uint64_t>((a & 0x3ffffu) >> 4);
    d |= static_cast<uint64_t>(LBO >> 4) << 16;
    d |= static_cast<uint64_t>(128u >> 4) << 32;
    return d;
}

DEV uint32_t
pack2(float lo, float hi) {
    const __nv_bfloat162 x = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&x);
}

#define WG_L8 "{%0,%1,%2,%3,%4,%5,%6,%7}"
#define WG_IO8(d) "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
#define WG_OUT8(d) "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])

DEV void
wg16_zero(float* d, const uint32_t* a, uint64_t b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %13, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 " WG_L8 ", {%8,%9,%10,%11}, %12, p, %14, %15, %16;\n}\n"
        : WG_OUT8(d)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(0), "n"(1), "n"(1), "n"(0));
}
DEV void
wg16_add(float* d, const uint32_t* a, uint64_t b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %13, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 " WG_L8 ", {%8,%9,%10,%11}, %12, p, %14, %15, %16;\n}\n"
        : WG_IO8(d)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1), "n"(1), "n"(1), "n"(0));
}

#define WG_L32                                                \
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define WG_IO32(d)                                                                                              \
    "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),  \
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])

#define WG_OUT32(d)                                                                                             \
    "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), \
        "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]),  \
        "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), \
        "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])

DEV void
wg64_zero(float* d, const uint32_t* a, uint64_t b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_L32
        ", {%32,%33,%34,%35}, %36, p, %38, %39, %40;\n}\n"
        : WG_OUT32(d)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(0), "n"(1), "n"(1), "n"(0));
}

DEV void
wg64_add(float* d, const uint32_t* a, uint64_t b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_L32
        ", {%32,%33,%34,%35}, %36, p, %38, %39, %40;\n}\n"
        : WG_IO32(d)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1), "n"(1), "n"(1), "n"(0));
}

// One LDSM fetches a whole 16x16 bf16 tile into the four mma.sync A-fragment
// registers; nvcc's WMMA load_matrix_sync lowers the same tile to eight generic
// 16 B loads (LD.E, not LDS) plus a MOVM transpose.
DEV void
ldm4(uint32_t* d, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(smem_u32(p)));
}
// Transposing LDSM: the fragment lands with two adjacent ROWS per register,
// which is what the mma B operand wants when the contraction index is the slow
// axis of the tile in shared memory (Tinv W / Tinv V contract over tokens).
DEV void
ldm4t(uint32_t* d, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(smem_u32(p)));
}
DEV void
mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

DEV void
wg_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
DEV void
wg_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
DEV void
wg_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
DEV void
async_smem_fence() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
DEV void
mbar_init(uint64_t* b, int c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(c) : "memory");
}
DEV void
mbar_expect(uint64_t* b, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
DEV void
bulk_load(void* dst, const void* src, int bytes, uint64_t* b) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
        "l"(src),
        "r"(bytes),
        "r"(smem_u32(b))
        : "memory");
}
DEV void
bulk_store(void* dst, const void* src, int bytes) {
    asm volatile(
        "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(smem_u32(src)), "r"(bytes)
        : "memory");
}
DEV void
bulk_store_commit() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
template <int N>
DEV void
bulk_store_wait() {
    asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(N) : "memory");
}
DEV void
mbar_wait(uint64_t* b, int phase) {
    asm volatile(
        "{ .reg .pred p;\n"
        "  W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "  @p bra D%=;\n"
        "  bra W%=;\n"
        "  D%=: }\n" ::"r"(smem_u32(b)),
        "r"(phase)
        : "memory");
}

// One contiguous per-(chunk, head) record, laid out exactly as the scan wants
// it in shared memory so PREP publishes and SCAN fetches it with one bulk copy.
struct __align__(128) Record {
    bf16 mw[2048];           // -(Tinv W)^T, GMMA B layout, [k=128 channels, n=16 tokens]
    bf16 qg[kChunk * kQgG];  //  (A*q/sqrt(D))^T, padded group stride kQgG
    bf16 kg[2048];           //  beta*k/A * A_total (raw k with a scalar gate), GMMA B layout [k=16 tokens, n=128 ch]
    bf16 z[256];             //  tril(Q' (beta*U)^T), GMMA B layout [k=16, n=16]
    bf16 ut[kChunk * kLdU];  //  Tinv V, row major [16 tokens][128 v], ld=kLdU
    float av[128];           //  A_total = exp(sum of g over the chunk)
};
static_assert(sizeof(Record) == 17920, "record layout");

DEV int
gmma_wn(int ch, int tok) {
    return (ch >> 3) * 128 + tok * 8 + (ch & 7);
}
DEV int
gmma_kn(int tok, int ch) {
    return (ch >> 6) * 1024 + (tok >> 3) * 512 + (ch & 63) * 8 + (tok & 7);
}

DEV bool
locate_chunk(int vc, const int* __restrict__ cu, int N, int& seq, int& lc, int& t0, int& te) {
    int prefix = 0;
    for (int n = 0; n < N; ++n) {
        const int s = cu[n], e = cu[n + 1];
        const int c = (e - s + kChunk - 1) / kChunk;
        if (vc < prefix + c) {
            seq = n;
            lc  = vc - prefix;
            t0  = s + lc * kChunk;
            te  = e;
            return true;
        }
        prefix += c;
    }
    return false;
}

}  // namespace

// ---------------------------------------------------------------- fused ----
namespace {

constexpr int kNS = 2;  // factor stages (producer writes c+1, consumer reads c)
constexpr int kNR = 2;  // raw-input stages

// Raw chunk inputs staged by cp.async.  V carries the ldmatrix padding because
// it is a wmma B operand; g/k/q are only ever read one channel per thread.
struct __align__(128) Raw {
    float g[kChunk * kDim];  // 8192
    bf16 k[kChunk * kDim];   // 4096
    bf16 q[kChunk * kDim];   // 4096
    bf16 v[kChunk * kLdA];   // 4352
    float beta[kChunk];      // 64
    float pad[16];           // 64
};
static_assert(sizeof(Raw) == 20864, "raw layout");

struct __align__(128) FusedSmem {
    Record st[kNS];
    Raw raw[kNR];
    bf16 wq[kChunk * kLdA];
    bf16 u[kChunk * kLdA];
    bf16 ost[kChunk * kLdA];  // output staging, TOKEN-major
    float prod[kChunk * kPS];
    bf16 tib[kChunk * kLdT];
    float red[128];
};

DEV void
cp16(void* dst, const void* src, bool pred) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(pred ? 16 : 0)
                 : "memory");
}
DEV void
cp4(void* dst, const void* src, bool pred) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(pred ? 4 : 0)
                 : "memory");
}
DEV void
cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
DEV void
cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

}  // namespace

// One CTA = one warpgroup = one (sequence, head, segment).  It carries the
// whole [128 v, 128 k] state in fp32 wgmma accumulators and ALSO builds each
// chunk's UT/WY factors itself one chunk ahead, so nothing round-trips through
// global memory: the only traffic is q/k/v/g in and o out.
// In-kernel input fusions, matching what FlashInfer calls
// use_qk_l2norm_in_kernel / use_gate_in_kernel / beta_is_logit. Applied to the
// STAGED tile in shared memory rather than on the way in, because the loads are
// cp.async bulk copies that cannot transform; the data is already resident, so
// the cost is arithmetic only and no extra global traffic.
#define KDA_FLAG_L2NORM 1
#define KDA_FLAG_SAFE_GATE 2
#define KDA_FLAG_BETA_SIGMOID 4

// Which fusions this translation unit is compiled for. cuda_host passes it as
// -D, so each combination is its own cubin (the cache is keyed on the compile
// options); 0 is the plain contract and compiles all three away.
#ifndef KDA_FUSED_FLAGS
#define KDA_FUSED_FLAGS 0
#endif

// Whether this translation unit is compiled for grouped VALUE heads. Also a -D
// rather than a runtime test: with it 0 the q/k address folds back to the
// shared one and the staging loop is byte-for-byte the pre-GQA kernel, which
// is what keeps the equal-head path (every existing caller) free.
#ifndef KDA_FUSED_GQA
#define KDA_FUSED_GQA 0
#endif

// Scalar gate: `gg` is [T, H], one log-decay per (token, head), instead of the
// per-key-channel [T, H, 128]. That is Gated DeltaNet's contract -- the same
// recurrence with a channel-constant gate -- and it is a -D for the same reason
// the flags are: the equal-gate path must not cost the per-channel one anything.
// The sixteen gates of a chunk are staged in the first sixteen words of Raw::g,
// so the shared-memory layout (and KDA_FUSED_SMEM_BYTES) is unchanged, and the
// kernel reads 4 B of gate per token where the per-channel form reads 512 B.
//
// The scalar build also changes HOW the chunk factors are formed. The
// per-channel kernel normally factors the decay as W = k*A and U = beta*k/A
// with A_t = exp(sum_{i<=t} g_i). Tiles whose inverse operand approaches the
// BF16 range limit instead form M/Z and the state suffix by direct products of
// per-token decay factors. The scalar gate commutes with the key contraction,
// so this build always takes its Gram products on the RAW operands and applies
// results as exp(c_r - c_j), r >= j -- every exponent is <= 0 and the worst
// case is an underflow to an exactly-negligible term:
//     M[r][j]  = beta_j (k_r . k_j) exp(c_r - c_j)            (j <  r)
//     Z[t][j]  = s beta_j (q_t . k_j) exp(c_t - c_j)          (j <= t)
//     dS       = sum_t (beta_t exp(c_15 - c_t) r_t) k_t^T          (r_t the token's residual)
//     Tinv W   = (Tinv diag(A)) K                              (A folded into Tinv's columns)
// Every bf16 key operand is the raw k, exact: the Gram products take raw q/k and
// beta_j multiplies their fp32 results, and the state update's factor multiplies
// the fp32 residual before it is rounded, so Record::kg is raw k. A bf16 beta*k
// would round beta inside M, and the inverse carries that into every token's
// residual, compounding along the sequence; a factor rounded into kg repeats the
// same rounding in every chunk whose keys repeat.
// q' = s A q is kept as is: it only meets the carried state, where an underflow
// of A_t is the right answer. Raw::g holds the working set: [0,16) the gates,
// [16,32) the prefix sums c_t in log2 units, [64,256) the bf16 tile Tinv diag(A).
#ifndef KDA_FUSED_SCALAR_GATE
#define KDA_FUSED_SCALAR_GATE 0
#endif
#if KDA_FUSED_SCALAR_GATE && (KDA_FUSED_FLAGS & KDA_FLAG_SAFE_GATE)
#error "the scalar-gate kernel takes the log-space gate directly; safe_gate is per-channel only"
#endif

// The decays above are formed from differences of in-chunk prefix sums, and a
// prefix sum cannot carry an arbitrarily large term: one gate of -1e8 (a hard
// reset, which GDN allows) absorbs every later gate of its chunk in fp32 and
// the differences come out 0. exp(g) is exactly zero in fp32 below about -104,
// so a gate below kGateFloor is READ as kGateFloor: the result is unchanged,
// -inf becomes representable, and the prefix of a chunk stays under 2^12, where
// fp32 still resolves about 1e-3 (the spacing at the bound, not a bound on the
// error the serial prefix adds accumulate). A NaN gate stays NaN. Scalar build only.
#if KDA_FUSED_SCALAR_GATE
constexpr float kGateFloor = -128.0f;
// Record::av holds one value per channel, and with a scalar gate the 128 are all
// A_total: the scan reads av[0], and av[kScalarKf + t] carries the state-update
// factor beta_t exp(c_15 - c_t) of token t of the chunk.
constexpr int kScalarKf = 128 - kChunk;
__device__ __forceinline__ float
gate_in(float g) {
    return g < kGateFloor ? kGateFloor : g;
}
#else
__device__ __forceinline__ float
gate_in(float g) {
    return g;
}
#endif

__device__ __forceinline__ float
kda_safe_gate(float raw, float ea, float dtb, float lb) {
    // lower_bound * sigmoid(exp(a_log) * (g + dt_bias)), the differentiable
    // "safe" gate the shipped models use.
    return lb * (1.0f / (1.0f + __expf(-(ea * (raw + dtb)))));
}

extern "C" __global__
__launch_bounds__(128, 2) void kda_fused(const bf16* __restrict__ gq,
                                         const bf16* __restrict__ gk,
                                         const bf16* __restrict__ gv,
                                         const float* __restrict__ gg,
                                         const float* __restrict__ gbeta,
                                         const int* __restrict__ cu,
                                         const float* __restrict__ gis,
                                         bf16* __restrict__ go,
                                         float* __restrict__ gfs,
                                         int N,
                                         int H,
                                         int P,
                                         const float* __restrict__ ga_log,
                                         const float* __restrict__ gdt_bias,
                                         float gate_lb,
                                         float q_scale,
                                         int HQ) {
    extern __shared__ __align__(128) char raws[];
    FusedSmem& sm = *reinterpret_cast<FusedSmem*>(raws);

    const int head = blockIdx.x;
    const int seq  = blockIdx.y / P;
    const int seg  = blockIdx.y - seq * P;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int lg = lane >> 2, tg = lane & 3;
    const int HD = H * kDim;
    // Grouped value attention: cuDNN carries the gate, beta, state and output at
    // HO = max(H_q, H_v) heads, which is what `H` is here, while q and k keep
    // their own (smaller) head count. Only their addressing differs -- each
    // value head reads the query head it is grouped under, and several CTAs
    // therefore stage the same q/k rows, which costs a re-read and no logic.
    constexpr bool f_gqa = KDA_FUSED_GQA != 0;
    const int HDQ        = f_gqa ? HQ * kDim : HD;
    const int qhead      = f_gqa ? head / (H / HQ) : head;

    // The fusion flags are fixed per graph node, so they are a COMPILE-TIME
    // constant: cuda_host passes -DKDA_FUSED_FLAGS and the cubin cache is keyed
    // on the compile options, giving one specialisation per combination. As
    // runtime branches they cost the no-fusion path 2.7-7.9% even though every
    // thread agrees on them -- uniform control flow does not guarantee unchanged
    // code generation, and it did not here.
    constexpr int flags   = KDA_FUSED_FLAGS;
    constexpr bool f_l2   = (flags & KDA_FLAG_L2NORM) != 0;
    constexpr bool f_gate = (flags & KDA_FLAG_SAFE_GATE) != 0;
    constexpr bool f_beta = (flags & KDA_FLAG_BETA_SIGMOID) != 0;
    const float g_ea      = f_gate ? __expf(ga_log[head]) : 0.0f;
    const float* g_db     = f_gate ? gdt_bias + head * kDim : nullptr;

    const int s0 = cu[seq], s1 = cu[seq + 1];
    const int chunks = (s1 - s0 + kChunk - 1) / kChunk;
    const long sbase = (static_cast<long>(seq) * H + head) * kDim * kDim;
    if (chunks == 0) {
        if (seg == 0 && gfs != nullptr)
            for (int i = tid; i < kDim * kDim; i += 128) gfs[sbase + i] = gis ? gis[sbase + i] : 0.0f;
        return;
    }
    const int slen = (chunks + P - 1) / P;
    const int c0   = min(seg * slen, chunks);
    const int c1   = min(c0 + slen, chunks);
    if (c0 >= c1) return;

    // ---- raw input staging -------------------------------------------------
    auto load_raw = [&](int chunk, int rb) {
        Raw& R       = sm.raw[rb];
        const int tb = s0 + chunk * kChunk;
#if KDA_FUSED_SCALAR_GATE
        // g : one fp32 per token
        if (tid < kChunk) cp4(&R.g[tid], gg + static_cast<long>(tb + tid) * H + head, tb + tid < s1);
#else
        // g : 16 rows x 512 B, four 16 B lanes-chunks per row
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = warp + 4 * it, d = 4 * lane;
            const int tk = tb + i;
            cp16(&R.g[i * kDim + d], gg + static_cast<long>(tk) * HD + head * kDim + d, tk < s1);
        }
#endif
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i = (tid >> 4) + 8 * it, d = 8 * (tid & 15);
            const int tk   = tb + i;
            const long ix  = static_cast<long>(tk) * HD + head * kDim + d;
            const long ixq = f_gqa ? (static_cast<long>(tk) * HDQ + qhead * kDim + d) : ix;
            cp16(&R.k[i * kDim + d], gk + ixq, tk < s1);
            cp16(&R.q[i * kDim + d], gq + ixq, tk < s1);
            cp16(&R.v[i * kLdA + d], gv + ix, tk < s1);
        }
        if (tid < kChunk) cp4(&R.beta[tid], gbeta + static_cast<long>(tb + tid) * H + head, tb + tid < s1);
        cp_commit();
    };

    // Warm-up length: walk back over whole chunks until the product of the
    // per-chunk state-attenuation bounds is under 2^kLogEps.  c0 <= chunks-1 here
    // so every probed chunk is full, and with L2-normalised keys and beta in
    // (0,1) every delta-rule factor (I - beta k k^T) is non-expansive, so the
    // bound is just max_d exp(sum_t g) times the entry-mixing allowance -- the
    // key norms and beta drop out, taking 16 shuffle reductions, 16 log2 and a
    // barrier per probe with them.
    //
    // The first candidate is ALWAYS the chunk the segment will replay, so it is
    // staged first and probed out of that tile: one cold fetch of g covers both
    // the probe and the gate scan, and the staging latency that the prologue used
    // to pay separately is now the probe's.  sm.red is double-buffered on the
    // parity of w so the fallback loop carries one barrier per probe.
    int w = 0;
    {
        float acc = 0.0f;
        if (c0 > 0) {
            load_raw(c0 - 1, (c0 - 1) % kNR);
            cp_wait<0>();
            __syncthreads();
#if KDA_FUSED_SCALAR_GATE
            // Every channel decays alike, so the max over channels is the value itself.
            const float* gp     = sm.raw[(c0 - 1) % kNR].g;
            constexpr int gstep = 1;
#else
            const float* gp     = sm.raw[(c0 - 1) % kNR].g + tid;
            constexpr int gstep = kDim;
#endif
            float su = 0.0f;
            // Read-only, so the transform is applied here rather than in place:
            // prep() transforms this same tile later, and doing it twice would
            // gate an already-gated value.
            const float db_t = f_gate ? g_db[tid] : 0.0f;
#pragma unroll
            for (int i = 0; i < kChunk; ++i) {
                const float gv = gate_in(gp[i * gstep]);
                su += f_gate ? kda_safe_gate(gv, g_ea, db_t, gate_lb) : gv;
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) su = fmaxf(su, __shfl_xor_sync(0xffffffffu, su, o));
            if (lane == 0) sm.red[warp] = su;
            __syncthreads();
            acc = fmaxf(fmaxf(sm.red[0], sm.red[1]), fmaxf(sm.red[2], sm.red[3])) * kLog2E + kMixLog2;
            w   = 1;
        }
        while (c0 - w > 0 && acc > kLogEps) {
#if KDA_FUSED_SCALAR_GATE
            const long gb = static_cast<long>(s0 + (c0 - w - 1) * kChunk) * H + head;
            const long gh = H;
#else
            const long gb = static_cast<long>(s0 + (c0 - w - 1) * kChunk) * HD + head * kDim + tid;
            const long gh = HD;
#endif
            float su         = 0.0f;
            const float db_t = f_gate ? g_db[tid] : 0.0f;
#pragma unroll
            for (int i = 0; i < kChunk; ++i) {
                const float gv = gate_in(gg[gb + static_cast<long>(i) * gh]);
                su += f_gate ? kda_safe_gate(gv, g_ea, db_t, gate_lb) : gv;
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) su = fmaxf(su, __shfl_xor_sync(0xffffffffu, su, o));
            float* rd = sm.red + 4 * (w & 1);
            if (lane == 0) rd[warp] = su;
            __syncthreads();
            acc += fmaxf(fmaxf(rd[0], rd[1]), fmaxf(rd[2], rd[3])) * kLog2E + kMixLog2;
            ++w;
        }
    }
    const int cs = c0 - w;

    // A truncated segment starts from a provably negligible state, so its first
    // chunk contracts nothing: the eight state wgmma, the query contraction and
    // the 128 decay multiplies all collapse, and the rank-16 update overwrites
    // the accumulator outright (scale-d = 0) instead of adding to zeros.
    const bool seeded = (cs == 0);
    float st[4][32];
    if (seeded) {
        const float* seed = gis ? gis + sbase : nullptr;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    const int row     = 64 * rh + warp * 16 + lg + 8 * ((i & 3) >> 1);
                    const int col     = j * 64 + 8 * (i >> 2) + 2 * tg + (i & 1);
                    st[2 * rh + j][i] = seed ? seed[row * kDim + col] : 0.0f;
                }
    }

    // ---- raw input staging -------------------------------------------------
    // ---- per-chunk factor build (producer half of the loop) ----------------
    auto prep = [&](int rb, int sb, int chunk) {
        Raw& R      = sm.raw[rb];
        Record& rec = sm.st[sb];

        // ---- in-kernel input fusions ---------------------------------------
        // prep() is the single consumer of each staged tile -- one call per
        // chunk, after that chunk's cp_wait -- so transforming in place here is
        // exactly once. (The warm-up probe reads g earlier, which is why IT
        // transforms on read instead of in place.) load_raw overwrites the
        // buffer before it is reused, so nothing compounds.
        if (flags) {
            // Rows past the end of the sequence were zero-filled by the load
            // predicate, and the rest of the kernel relies on that: a padded
            // gate must stay 0 and a padded beta must stay 0. Both transforms
            // map 0 to something non-zero (the gate to lb*sigmoid(ea*dt_bias),
            // the sigmoid to 0.5), so they are masked to the real rows. Without
            // this only PARTIAL tail chunks are wrong, which is why equal-split
            // varlen shapes did not catch it.
            const int valid = min(kChunk, s1 - (s0 + chunk * kChunk));
            if (f_gate) {
#pragma unroll 4
                for (int idx = tid; idx < kChunk * kDim; idx += 128)
                    if ((idx >> 7) < valid) R.g[idx] = kda_safe_gate(R.g[idx], g_ea, g_db[idx & (kDim - 1)], gate_lb);
            }
            if (f_beta && tid < kChunk && tid < valid) R.beta[tid] = 1.0f / (1.0f + __expf(-R.beta[tid]));
            if (f_l2) {
                // One token row per WARP, four rows per warp over the 16-row
                // tile, each lane owning four consecutive channels (8 B). The
                // obvious mapping -- 8 lanes per row, 16 scalar channels each --
                // costs 8-way shared-memory bank conflicts and measured 2.14x on
                // the whole kernel; this one is 2-way and vectorised.
                // The shared LA contract (#1454): x * rsqrt(sum(x * x) + 1e-6) in
                // fp32, so a zero-filled out-of-range row stays zero.
#pragma unroll
                for (int r = warp; r < kChunk; r += 4) {
                    const int d        = lane * 4;
                    __nv_bfloat162* qp = reinterpret_cast<__nv_bfloat162*>(&R.q[r * kDim + d]);
                    __nv_bfloat162* kp = reinterpret_cast<__nv_bfloat162*>(&R.k[r * kDim + d]);
                    const float2 q0 = __bfloat1622float2(qp[0]), q1 = __bfloat1622float2(qp[1]);
                    const float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
                    float sq = q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y;
                    float sk = k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y;
#pragma unroll
                    for (int o = 16; o; o >>= 1) {
                        sq += __shfl_xor_sync(0xffffffffu, sq, o);
                        sk += __shfl_xor_sync(0xffffffffu, sk, o);
                    }
                    const float rq = rsqrtf(sq + 1e-6f);
                    const float rk = rsqrtf(sk + 1e-6f);
                    qp[0]          = __floats2bfloat162_rn(q0.x * rq, q0.y * rq);
                    qp[1]          = __floats2bfloat162_rn(q1.x * rq, q1.y * rq);
                    kp[0]          = __floats2bfloat162_rn(k0.x * rk, k0.y * rk);
                    kp[1]          = __floats2bfloat162_rn(k1.x * rk, k1.y * rk);
                }
            }
            __syncthreads();
        }
        // Gate prefix scan over a CHANNEL PAIR x TOKEN OCTET tile: a thread owns
        // two adjacent channels for eight tokens, so every g/k/q load and every
        // W/q'/u store moves 4-8 B instead of 2-4 B, and the serial exp2 chain is
        // eight steps instead of sixteen.  The upper octet picks up the lower
        // octet's two prefix sums through shared memory.  The chunk total is just
        // the last prefix, so no separate summation pass over g is needed, and
        // beta*k/A * A_total is folded into the republish, which also removes a
        // whole 16x128 bf16 staging tile from shared memory.
        const int cp = tid & 63, oc = tid >> 6;
        const int dd0 = 2 * cp, t0 = 8 * oc;
        // The gate of token i for this thread's channel pair.
#if KDA_FUSED_SCALAR_GATE
        auto gate2 = [&](int i) {
            const float gi = gate_in(R.g[i]);
            return make_float2(gi, gi);
        };
#else
        auto gate2 = [&](int i) { return *reinterpret_cast<const float2*>(&R.g[i * kDim + dd0]); };
#endif
#if KDA_FUSED_SCALAR_GATE
        // c_t in log2 units for the difference-form scalings below. One thread per
        // token; published by the same barrier that publishes W, q' and u.
        if (tid < kChunk) {
            float c = 0.0f;
#pragma unroll
            for (int i = 0; i < kChunk; ++i)
                if (i <= tid) c += gate_in(R.g[i]);
            R.g[kChunk + tid] = c * kLog2E;
        }
#endif
        float c0 = 0.0f, c1 = 0.0f;
        bool local_steep = false;
        if (oc) {
            // Upper-octet threads re-read the lower octet's eight g pairs to build
            // their own prefix.  That is strictly cheaper than exchanging it through
            // shared memory: the lower half does no prefix work at all, and the
            // __syncthreads the exchange needed disappears (barriers were 20% of all
            // warp stalls).
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 gg2 = gate2(i);
                c0 += gg2.x;
                c1 += gg2.y;
            }
        }
        float bet[8];
        *reinterpret_cast<float4*>(bet)     = *reinterpret_cast<const float4*>(&R.beta[t0]);
        *reinterpret_cast<float4*>(bet + 4) = *reinterpret_cast<const float4*>(&R.beta[t0 + 4]);
        float d0 = 1.0f, d1 = 1.0f;
        // The three operand loads run one token AHEAD of the stores that consume
        // them.  Everything here lives in shared memory and the publishes go out
        // through uint32 casts, so the compiler has to assume a store could alias
        // the next iteration's load and keeps the whole eight-token body serialised
        // on a shared round trip; issuing the loads first breaks that chain and
        // costs three registers.  NCU put the g load at the top of this kernel's
        // short-scoreboard stalls.
        float2 gg2        = gate2(t0);
        __nv_bfloat162 k2 = *reinterpret_cast<const __nv_bfloat162*>(&R.k[t0 * kDim + dd0]);
        __nv_bfloat162 q2 = *reinterpret_cast<const __nv_bfloat162*>(&R.q[t0 * kDim + dd0]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t             = t0 + i;
            const float2 gc         = gg2;
            const __nv_bfloat162 kc = k2, qc = q2;
            if (i < 7) {
                const int tn = t + 1;
                gg2          = gate2(tn);
                k2           = *reinterpret_cast<const __nv_bfloat162*>(&R.k[tn * kDim + dd0]);
                q2           = *reinterpret_cast<const __nv_bfloat162*>(&R.q[tn * kDim + dd0]);
            }
            c0 += gc.x;
            c1 += gc.y;
            d0 = exp2f(c0 * kLog2E);
#if KDA_FUSED_SCALAR_GATE
            d1 = d0;  // c1 == c0: one exp2 per token instead of two
#else
            d1 = exp2f(c1 * kLog2E);
#endif
            const float kx0 = __bfloat162float(kc.x), kx1 = __bfloat162float(kc.y);
            const float b = bet[i];
#if KDA_FUSED_SCALAR_GATE
            // Raw k for the Gram product, and raw q into the output staging tile,
            // which is idle here: the scan drained it before this prep was issued
            // and refills it only after prep returns.
            *reinterpret_cast<uint32_t*>(&sm.wq[t * kLdA + dd0])  = *reinterpret_cast<const uint32_t*>(&kc);
            *reinterpret_cast<uint32_t*>(&sm.ost[t * kLdA + dd0]) = *reinterpret_cast<const uint32_t*>(&qc);
#else
            *reinterpret_cast<uint32_t*>(&sm.wq[t * kLdA + dd0]) = pack2(kx0 * d0, kx1 * d1);
#endif
            // q' is published ONLY into its GMMA B tile.  An 8-channel group of that
            // tile is a contiguous [16 tok][8 ch] block with row stride 8, i.e. an
            // ldmatrix-addressable tile in its own right, so the Z product reads it
            // straight from there and the second [token][channel] copy disappears.
            *reinterpret_cast<uint32_t*>(&rec.qg[(dd0 >> 3) * kQgG + t * 8 + (dd0 & 7)]) =
                pack2(__bfloat162float(qc.x) * d0 * q_scale, __bfloat162float(qc.y) * d1 * q_scale);
#if KDA_FUSED_SCALAR_GATE
            // Raw k, not beta*k (see the scalar-gate notes above): beta_j is applied
            // in fp32 to the M, Z and kg results below.
            (void)b;
            *reinterpret_cast<uint32_t*>(&sm.u[t * kLdA + dd0]) = *reinterpret_cast<const uint32_t*>(&kc);
#else
            const float u0 = b * kx0 / d0, u1 = b * kx1 / d1;
            local_steep |=
                !isfinite(u0) || !isfinite(u1) || fabsf(u0) > kBf16InverseLimit || fabsf(u1) > kBf16InverseLimit;
            *reinterpret_cast<uint32_t*>(&sm.u[t * kLdA + dd0]) = pack2(u0, u1);
#endif
        }
        if (oc) {
            rec.av[dd0]     = d0;
            rec.av[dd0 + 1] = d1;
#if !KDA_FUSED_SCALAR_GATE
            local_steep |= c0 * kLog2E < kSteepLog2Prefix || c1 * kLog2E < kSteepLog2Prefix;
#endif
        }
#if KDA_FUSED_SCALAR_GATE
        __syncthreads();
        const bool steep_tile = false;
#else
        // The upper octet sees the total prefix; both octets see their own
        // inverse operands. One CTA vote therefore also covers unnormalised keys.
        const bool steep_tile = __syncthreads_or(local_steep ? 1 : 0) != 0;
        if (steep_tile) {
            // The prefix exponentials in W and Q decay are already published.
            // Replace the gate logs by per-token factors so every remaining
            // interval is a non-expanding product, never a prefix difference.
            for (int idx = tid; idx < kChunk * kDim; idx += 128) R.g[idx] = exp2f(R.g[idx] * kLog2E);
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t   = t0 + i;
                float suffix0 = 1.0f, suffix1 = 1.0f;
                for (int j = t + 1; j < kChunk; ++j) {
                    suffix0 *= R.g[j * kDim + dd0];
                    suffix1 *= R.g[j * kDim + dd0 + 1];
                }
                const __nv_bfloat162 k2_ = *reinterpret_cast<const __nv_bfloat162*>(&R.k[t * kDim + dd0]);
                *reinterpret_cast<uint32_t*>(&sm.u[t * kLdA + dd0]) =
                    pack2(bet[i] * __bfloat162float(k2_.x) * suffix0, bet[i] * __bfloat162float(k2_.y) * suffix1);
            }
            __syncthreads();
        }
#endif
        // GMMA republish.  Both destinations are walked so that the two bf16 a
        // lane moves are adjacent in the GMMA tile -- channel-adjacent for q',
        // token-adjacent for beta*k/A -- so every transfer is a 4 B load/store
        // pair landing one lane per bank instead of two 2 B ones.
        using FA  = wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major>;
        using FBc = wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major>;
        using FBr = wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major>;
        using FC  = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
        // Warps 0-1 own the two 16x16 products and the triangular inverse; warps
        // 2-3 own the GMMA republish.  Splitting them this way removes the barrier
        // that used to sit between the M product and the inverse (both live on
        // warp 0, so a __syncwarp covers it) and stops warps 2-3 idling through the
        // inverse's serial forward substitution.
        if (warp < 2) {
            // Both operands live at [token][channel] with the same stride, and the
            // mma B fragment wants two adjacent CHANNELS per register for a fixed
            // token -- exactly what a plain (non-transposing) LDSM of that tile
            // produces -- so A (W or q') and B ((beta U)^T) share one address form.
            // Matrices 0..3 of the x4 load are (tok 0-7, ch 0-7), (tok 8-15, ch 0-7),
            // (tok 0-7, ch 8-15), (tok 8-15, ch 8-15), which is the A fragment as-is
            // and pairs as {0,2} / {1,3} for the two eight-token halves of B.
            const int lrow = (lane & 7) + 8 * ((lane >> 3) & 1);
            const int lcol = 8 * (lane >> 4);
            const bf16* ap;
            int astr;
            if (warp == 0) {
                ap   = &sm.wq[lrow * kLdA + lcol];
                astr = kChunk;
            } else {
#if KDA_FUSED_SCALAR_GATE
                ap   = &sm.ost[lrow * kLdA + lcol];  // raw q, same form as W
                astr = kChunk;
#else
                ap   = &rec.qg[(lane >> 4) * kQgG + lrow * 8];
                astr = 2 * kQgG;
#endif
            }
            float acc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
#pragma unroll
            for (int kb = 0; kb < kDim / kChunk; ++kb) {
                uint32_t fa[4], fb[4];
                ldm4(fa, ap + kb * astr);
                ldm4(fb, &sm.u[lrow * kLdA + kb * kChunk + lcol]);
                mma16816(acc, fa, fb[0], fb[2]);
                mma16816(acc + 4, fa, fb[1], fb[3]);
            }
            if (warp == 0) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = lg + 8 * (e & 1);
                    const int col = 8 * (e >> 1) + 2 * tg;
#if KDA_FUSED_SCALAR_GATE
                    // Only the strict lower triangle is read by the inverse below.
                    const float* cs_ = &R.g[kChunk];
                    // The mask is applied to the EXPONENT as well as to the product, so a
                    // masked entry never forms exp2 of a large positive number (--use_fast_math
                    // may evaluate both arms of the select), while a live entry is not clamped:
                    // a positive gate (alpha > 1) is out of contract but still exact.
                    const bool m0 = col < row, m1 = col + 1 < row;
                    // Loaded only where m0 (m1 implies m0) reads it, and volatile so the load is
                    // neither hoisted nor shared with warp 1's: a lane whose entries are all masked
                    // must not reach the barrier below with a load of this stage unread (Rule 11).
                    const float cr = m0 ? *reinterpret_cast<const volatile float*>(&cs_[row]) : 0.0f;
                    // beta_j in fp32 on the raw Gram product (column j = col), loaded the same way.
                    const float b0           = m0 ? *reinterpret_cast<const volatile float*>(&R.beta[col]) : 0.0f;
                    const float b1           = m1 ? *reinterpret_cast<const volatile float*>(&R.beta[col + 1]) : 0.0f;
                    sm.prod[row * kPS + col] = m0 ? acc[2 * e] * b0 * exp2f(m0 ? cr - cs_[col] : 0.0f) : 0.0f;
                    sm.prod[row * kPS + col + 1] =
                        m1 ? acc[2 * e + 1] * b1 * exp2f(m1 ? cr - cs_[col + 1] : 0.0f) : 0.0f;
#else
                    sm.prod[row * kPS + col]     = acc[2 * e];
                    sm.prod[row * kPS + col + 1] = acc[2 * e + 1];
#endif
                }
                __syncwarp();
            } else {
                // Z goes straight from the accumulator into its GMMA B tile: element
                // pair (2e, 2e+1) is two adjacent r-tokens, i.e. two adjacent bf16, so
                // the whole 16x16 masked transpose is four conflict-free 4 B stores.
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int tq = lg + 8 * (e & 1);
                    const int tr = 8 * (e >> 1) + 2 * tg;
#if KDA_FUSED_SCALAR_GATE
                    const float* cs_ = &R.g[kChunk];
                    const bool m0 = tr <= tq, m1 = tr + 1 <= tq;  // masked in the exponent too, as for M
                    // As for cr above: loaded only where m0 (m1 implies m0) reads it.
                    const float cq = m0 ? *reinterpret_cast<const volatile float*>(&cs_[tq]) : 0.0f;
                    // beta_j of the key token (j = tr), as for M.
                    const float b0 = m0 ? *reinterpret_cast<const volatile float*>(&R.beta[tr]) : 0.0f;
                    const float b1 = m1 ? *reinterpret_cast<const volatile float*>(&R.beta[tr + 1]) : 0.0f;
                    const float v0 = m0 ? acc[2 * e] * b0 * q_scale * exp2f(m0 ? cq - cs_[tr] : 0.0f) : 0.0f;
                    const float v1 = m1 ? acc[2 * e + 1] * b1 * q_scale * exp2f(m1 ? cq - cs_[tr + 1] : 0.0f) : 0.0f;
#else
                    const float v0 = (tr <= tq) ? acc[2 * e] : 0.0f;
                    const float v1 = (tr + 1 <= tq) ? acc[2 * e + 1] : 0.0f;
#endif
                    *reinterpret_cast<uint32_t*>(&rec.z[(e >> 1) * 128 + tq * 8 + 2 * tg]) = pack2(v0, v1);
                }
            }
            if (steep_tile) {
                // Finish the factored stores before overwriting them; the direct
                // contraction deliberately has no data dependence on the MMA.
                __syncwarp();
                // The factored MMA may contain 0 * inf. Overwrite every M/Z
                // entry with the direct per-channel contraction. The interval
                // [source, destination] multiplies token factors only, so its
                // exponent never becomes positive and later mild gates survive
                // an earlier large spike.
                for (int p = lane; p < kChunk * kChunk; p += 32) {
                    const int row = p >> 4, col = p & 15;
                    float sum = 0.0f;
                    if (warp == 0) {
                        if (col < row) {
                            for (int d = 0; d < kDim; ++d) {
                                float decay = 1.0f;
                                for (int j = col + 1; j <= row; ++j) decay *= R.g[j * kDim + d];
                                sum += __bfloat162float(R.k[row * kDim + d]) * __bfloat162float(R.k[col * kDim + d]) *
                                       decay;
                            }
                        }
                        sm.prod[row * kPS + col] = sum * R.beta[col];
                    } else {
                        if (col <= row) {
                            for (int d = 0; d < kDim; ++d) {
                                float decay = 1.0f;
                                for (int j = col + 1; j <= row; ++j) decay *= R.g[j * kDim + d];
                                sum += __bfloat162float(R.q[row * kDim + d]) * __bfloat162float(R.k[col * kDim + d]) *
                                       decay;
                            }
                        }
                        rec.z[(col >> 3) * 128 + row * 8 + (col & 7)] =
                            __float2bfloat16_rn(sum * R.beta[col] * q_scale);
                    }
                }
                if (warp == 0) __syncwarp();
            }
        } else {
            // Same shared-memory aliasing chain as the gate scan: the publish is a
            // uint32 store into the record and the next iteration's operands come out
            // of sm.u, so the sixteen steps serialise on a shared round trip unless
            // the loads are issued a step early.
            const int m = lane & 3, dl = lane >> 2;
            const int i0       = 2 * m;
            const int dd_first = (warp & 1) * 64 + dl;  // idx = (warp&1)*16, it = 0
            float na           = rec.av[dd_first];
            float nu0          = __bfloat162float(sm.u[i0 * kLdA + dd_first]);
            float nu1          = __bfloat162float(sm.u[(i0 + 1) * kLdA + dd_first]);
#if KDA_FUSED_SCALAR_GATE
            // kg is the raw k (exact in bf16). The state update's per-token factor
            // beta_t exp(c_15 - c_t) goes onto the fp32 residuals in the scan instead
            // (see kScalarKf), so the one key operand every chunk reuses is never rounded
            // with a factor in it. Lanes 0-3 of warp 2 cover the sixteen tokens.
            if (warp == 2 && dl == 0) {
                const float* cs_           = &R.g[kChunk];
                const float ce             = cs_[kChunk - 1];
                rec.av[kScalarKf + i0]     = R.beta[i0] * exp2f(ce - cs_[i0]);
                rec.av[kScalarKf + i0 + 1] = R.beta[i0 + 1] * exp2f(ce - cs_[i0 + 1]);
                rec.av[kScalarKf + i0 + 8] = R.beta[i0 + 8] * exp2f(ce - cs_[i0 + 8]);
                rec.av[kScalarKf + i0 + 9] = R.beta[i0 + 9] * exp2f(ce - cs_[i0 + 9]);
            }
#endif
#pragma unroll
            for (int it = 0; it < 16; ++it) {
                const int idx = (warp & 1) * 16 + it;
                const int dd  = (idx >> 1) * 8 + dl;  // channel
                const int i   = (idx & 1) * 8 + i0;   // even token inside an octet
                const float a = na, u0 = nu0, u1 = nu1;
                if (it < 15) {
                    const int nidx = idx + 1;
                    const int nd   = (nidx >> 1) * 8 + dl;
                    const int ni   = (nidx & 1) * 8 + i0;
                    na             = rec.av[nd];
                    nu0            = __bfloat162float(sm.u[ni * kLdA + nd]);
                    nu1            = __bfloat162float(sm.u[(ni + 1) * kLdA + nd]);
                }
#if KDA_FUSED_SCALAR_GATE
                (void)a;
                *reinterpret_cast<uint32_t*>(&rec.kg[(dd >> 6) * 1024 + (i >> 3) * 512 + (dd & 63) * 8 + (i & 7)]) =
                    pack2(u0, u1);
#else
                uint32_t* kg =
                    reinterpret_cast<uint32_t*>(&rec.kg[(dd >> 6) * 1024 + (i >> 3) * 512 + (dd & 63) * 8 + (i & 7)]);
                if (steep_tile) {
                    *kg = pack2(u0, u1);  // sm.u already carries the bounded suffix decay
                } else {
                    *kg = pack2(u0 * a, u1 * a);
                }
#endif
            }
        }
        if (warp == 0) {
            const int col = lane;
            float ti[kChunk];
#pragma unroll
            for (int r = 0; r < kChunk; ++r) {
                float a0 = (r == col) ? 1.0f : 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int j = 0; j < r; ++j) {
                    const float m = sm.prod[r * kPS + j];
                    if ((j & 3) == 0)
                        a0 = fmaf(-m, ti[j], a0);
                    else if ((j & 3) == 1)
                        a1 = fmaf(-m, ti[j], a1);
                    else if ((j & 3) == 2)
                        a2 = fmaf(-m, ti[j], a2);
                    else
                        a3 = fmaf(-m, ti[j], a3);
                }
                ti[r] = (col <= r) ? ((a0 + a1) + (a2 + a3)) : 0.0f;
            }
            if (col < kChunk) {
#pragma unroll
                for (int r = 0; r < kChunk; ++r) sm.tib[r * kLdT + col] = __float2bfloat16_rn(ti[r]);
#if KDA_FUSED_SCALAR_GATE
                // Tinv diag(A): column j carries A_j, so Tinv W becomes this tile
                // times the raw keys. Tinv is lower triangular, so A_j >= A_r on every
                // non-zero entry and an underflowing A_j drops a negligible term.
                bf16* tw          = reinterpret_cast<bf16*>(&R.g[4 * kChunk]);
                const float a_col = exp2f(R.g[kChunk + col]);
#pragma unroll
                for (int r = 0; r < kChunk; ++r) tw[r * kLdT + col] = __float2bfloat16_rn(ti[r] * a_col);
#endif
            }
        }
        __syncthreads();
        {
            const int lrow = (lane & 7) + 8 * ((lane >> 3) & 1);
            const int lcol = 8 * (lane >> 4);
            uint32_t ti[4];
            ldm4(ti, &sm.tib[lrow * kLdT + lcol]);
#if KDA_FUSED_SCALAR_GATE
            uint32_t tiw[4];
            ldm4(tiw, reinterpret_cast<const bf16*>(&R.g[4 * kChunk]) + lrow * kLdT + lcol);
#else
            const uint32_t* tiw = ti;
#endif
#pragma unroll
            uint32_t bwv[2][2][4];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                ldm4t(bwv[blk][0], &sm.wq[lrow * kLdA + warp * 32 + blk * 16 + lcol]);
                ldm4t(bwv[blk][1], &R.v[lrow * kLdA + warp * 32 + blk * 16 + lcol]);
            }
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int cb = warp * 32 + blk * 16;
                float cw[8], cv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    cw[i] = 0.0f;
                    cv[i] = 0.0f;
                }
                const uint32_t* bw = bwv[blk][0];
                const uint32_t* bv = bwv[blk][1];
                mma16816(cw, tiw, bw[0], bw[1]);
                mma16816(cw + 4, tiw, bw[2], bw[3]);
                mma16816(cv, ti, bv[0], bv[1]);
                mma16816(cv + 4, ti, bv[2], bv[3]);
                // Publish both 16x16 tiles straight out of the accumulators.  Element
                // pair (2e, 2e+1) is two adjacent channels, which is two adjacent bf16
                // in both destination layouts, so each tile costs four 4 B stores
                // instead of a 16-store round trip through an fp32 scratch tile.
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int t  = lg + 8 * (e & 1);
                    const int cc = 8 * (e >> 1) + 2 * tg;
                    *reinterpret_cast<uint32_t*>(&rec.mw[((cb + cc) >> 3) * 128 + t * 8 + (cc & 7)]) =
                        pack2(-cw[2 * e], -cw[2 * e + 1]);
                    *reinterpret_cast<uint32_t*>(&rec.ut[t * kLdU + cb + cc]) = pack2(cv[2 * e], cv[2 * e + 1]);
                }
            }
        }
    };

    // ---- prologue ----------------------------------------------------------
    // w == 1 is the only outcome the shipped gate range produces, and in that
    // case the probe already staged and published raw[cs]; only the rare deeper
    // walk-back has to fetch it.
    if (w != 1) {
        load_raw(cs, cs % kNR);
        if (cs + 1 < c1) {
            load_raw(cs + 1, (cs + 1) % kNR);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
    } else if (cs + 1 < c1) {
        load_raw(cs + 1, (cs + 1) % kNR);
    }
    __syncthreads();
    prep(cs % kNR, cs % kNS, cs);
    __syncthreads();

    int pend = -1;  // chunk whose output sits staged in sm.ost
    for (int chunk = cs; chunk < c1; ++chunk) {
        const Record& R = sm.st[chunk % kNS];
        const bool emit = chunk >= c0;

        // Drain the previous chunk's staged output.  It was written before the
        // closing barrier of the last iteration, so every lane can pull 16 B and a
        // warp's stores cover two full 256 B output rows instead of eight
        // half-used sectors per store instruction.
        if (pend >= 0) {
            const int tb = s0 + pend * kChunk;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int u   = tid + 128 * it;
                const int tok = u >> 4, vb = 8 * (u & 15);
                if (tb + tok < s1)
                    *reinterpret_cast<uint4*>(go + (static_cast<long>(tb + tok) * H + head) * kDim + vb) =
                        *reinterpret_cast<const uint4*>(&sm.ost[tok * kLdA + vb]);
            }
            pend = -1;
        }

        // One descriptor per operand per chunk: stepping k blocks is +512 B on the
        // address, i.e. +32 on the encoded field, so the 32 per-chunk cvta/shift
        // sequences collapse to four.
        const uint64_t dmw = gdesc16(R.mw), dqg = gdesc16<kQgLbo>(R.qg);
        float r[2][8], out[2][8];
        uint32_t ra[2][4];
#if KDA_FUSED_SCALAR_GATE
        // ra feeds the output (Z); rk = r * beta_t exp(c_15 - c_t) feeds the state update
        // against the raw keys in kg. This thread's tokens are 2tg, 2tg+1, 8+2tg and 9+2tg.
        uint32_t rk[2][4];
        const float fk[4] = {R.av[kScalarKf + 2 * tg],
                             R.av[kScalarKf + 2 * tg + 1],
                             R.av[kScalarKf + 8 + 2 * tg],
                             R.av[kScalarKf + 9 + 2 * tg]};
#endif
        // Seed the state contraction's accumulator with Tinv V and let the eight
        // wgmma accumulate straight onto it.  The shared loads move ahead of the
        // fence, where their latency overlaps the repack, and the sixteen adds that
        // used to sit between the wait and the bf16 repack disappear.
#pragma unroll
        for (int rh = 0; rh < 2; ++rh)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = 64 * rh + warp * 16 + lg + 8 * ((i & 3) >> 1);
                const int tok = 8 * (i >> 2) + 2 * tg + (i & 1);
                r[rh][i]      = __bfloat162float(R.ut[tok * kLdU + row]);
            }
        const bool zero_start = (chunk == cs) && !seeded;
        if (zero_start) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ra[rh][i] = pack2(r[rh][2 * i], r[rh][2 * i + 1]);
#if KDA_FUSED_SCALAR_GATE
                    rk[rh][i] = pack2(r[rh][2 * i] * fk[2 * (i >> 1)], r[rh][2 * i + 1] * fk[2 * (i >> 1) + 1]);
#endif
                }
        } else {
            uint32_t a[8][4];
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int i = 0; i < 32; i += 2)
                        a[4 * j + (i >> 3)][(i & 7) >> 1] = pack2(st[2 * rh + j][i], st[2 * rh + j][i + 1]);
                wg_fence();
#pragma unroll
                for (int kb = 0; kb < 8; ++kb) wg16_add(r[rh], a[kb], dmw + kb * 32);
                wg_commit();
                wg16_zero(out[rh], a[0], dqg);
#pragma unroll
                for (int kb = 1; kb < 8; ++kb) wg16_add(out[rh], a[kb], dqg + kb * (kQgLbo / 8));
                wg_commit();
                if (rh) {
                    // The per-channel decay of the retained state depends on nothing the
                    // two contractions produce, and both bf16 A fragments have already
                    // been built, so it fits entirely inside the second group's shadow.
#pragma unroll
                    for (int j = 0; j < 2; ++j)
#pragma unroll
                        for (int i = 0; i < 32; i += 2) {
                            const int col = j * 64 + 8 * (i >> 2) + 2 * tg;
#if KDA_FUSED_SCALAR_GATE
                            const float a0 = R.av[0], a1 = a0;
#else
                            const float a0 = R.av[col], a1 = R.av[col + 1];
#endif
                            st[j][i] *= a0;
                            st[j][i + 1] *= a1;
                            st[2 + j][i] *= a0;
                            st[2 + j][i + 1] *= a1;
                        }
                }
                wg_wait<0>();
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ra[rh][i] = pack2(r[rh][2 * i], r[rh][2 * i + 1]);
#if KDA_FUSED_SCALAR_GATE
                    rk[rh][i] = pack2(r[rh][2 * i] * fk[2 * (i >> 1)], r[rh][2 * i + 1] * fk[2 * (i >> 1) + 1]);
#endif
                }
            }
        }
        const uint64_t dz = gdesc16(R.z), d_kg = gdesc64(R.kg);
        wg_fence();
        if (zero_start) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
#if KDA_FUSED_SCALAR_GATE
                wg64_zero(st[2 * rh + 0], rk[rh], d_kg);
                wg64_zero(st[2 * rh + 1], rk[rh], d_kg + 128);
#else
                wg64_zero(st[2 * rh + 0], ra[rh], d_kg);
                wg64_zero(st[2 * rh + 1], ra[rh], d_kg + 128);
#endif
            }
        } else {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                wg16_add(out[rh], ra[rh], dz);
#if KDA_FUSED_SCALAR_GATE
                wg64_add(st[2 * rh + 0], rk[rh], d_kg);
                wg64_add(st[2 * rh + 1], rk[rh], d_kg + 128);
#else
                wg64_add(st[2 * rh + 0], ra[rh], d_kg);
                wg64_add(st[2 * rh + 1], ra[rh], d_kg + 128);
#endif
            }
        }
        wg_commit();

        // Build chunk+1's factors while the state update is in flight.  No barrier
        // is needed before the staging load: everything between the previous
        // iteration's closing __syncthreads and here touches only registers and the
        // record the scan is reading, and raw[(chunk+2) % kNR] was last read by
        // prep(chunk) one iteration ago.
        if (chunk + 1 < c1) {
            if (chunk + 2 < c1) {
                load_raw(chunk + 2, (chunk + 2) % kNR);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            prep((chunk + 1) % kNR, (chunk + 1) % kNS, chunk + 1);
        } else {
            // Nothing else separates this chunk's staging store from the drain that
            // read the previous one at the top of this iteration.
            __syncthreads();
        }
        wg_wait<0>();

        if (emit) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row            = 64 * rh + warp * 16 + lg + 8 * ((i & 3) >> 1);
                    const int tok            = 8 * (i >> 2) + 2 * tg + (i & 1);
                    sm.ost[tok * kLdA + row] = __float2bfloat16_rn(out[rh][i]);
                }
            pend = chunk;
        }
        __syncthreads();
    }
    if (pend >= 0) {
        const int tb = s0 + pend * kChunk;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u   = tid + 128 * it;
            const int tok = u >> 4, vb = 8 * (u & 15);
            if (tb + tok < s1)
                *reinterpret_cast<uint4*>(go + (static_cast<long>(tb + tok) * H + head) * kDim + vb) =
                    *reinterpret_cast<const uint4*>(&sm.ost[tok * kLdA + vb]);
        }
        pend = -1;
    }

    if (c1 == chunks && gfs != nullptr) {
        float* fs = gfs + sbase;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < 32; i += 2) {
                    const int row = 64 * rh + warp * 16 + lg + 8 * ((i & 3) >> 1);
                    const int col = j * 64 + 8 * (i >> 2) + 2 * tg;
                    float* p      = fs + static_cast<long>(row) * kDim + col;
                    p[0]          = st[2 * rh + j][i];
                    p[1]          = st[2 * rh + j][i + 1];
                }
    }
}

// Host-readable copy of the kernel's dynamic shared-memory requirement, so the
// launcher never has to restate sizeof(FusedSmem) and cannot drift from it.
// The launcher must know sizeof(FusedSmem) to size the dynamic shared-memory
// allocation. It cannot be read back from the module: NVRTC internalises a
// __device__ variable no kernel references (it lands in the cubin as a LOCAL
// symbol, which cuModuleGetGlobal cannot resolve), and nvrtcAddNameExpression
// does not apply to variables. So cuda_host.py owns the number and passes it
// in, and this assert makes any future change to the struct a loud compile
// error in CI rather than a silently undersized launch.
#ifdef KDA_FUSED_SMEM_BYTES
static_assert(sizeof(FusedSmem) == KDA_FUSED_SMEM_BYTES,
              "cuda_host.SMEM_BYTES disagrees with sizeof(FusedSmem); update it");
#endif
