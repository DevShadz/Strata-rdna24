// src/kernels/cuda/qsa_prompt_attn_w32.cu - the prompt path's QSA attention on AMD RDNA in FP32/FDOT2 (wave32, FP16 KV).
//
// A HIP build without matrix cores (e.g. RDNA2 gfx1030/1031/1032) or on FP16 KV otherwise falls back to
// `qsa_decode_attn_batch` on every prompt. This kernel keeps the per-query selection and reads the FP16 pools with one
// block per (query, KV head) walking selected cells in steps of 32 cells per wave with online softmax:
//   * STRATA_NO_WAVE32_PATTN=1 keeps the old kernel; wave64 devices keep it as well.
//   * STRATA_W32_FDOT2=0 selects the plain FP32 FMA score/value kernel (`prompt_attn_w32_kernel`); default is
//     `prompt_attn_w32_fdot2_kernel` using v_dot2_f32_f16 on RDNA2+ (FP32 FMA fallback on RDNA1).
#include "strata/core/emulate.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // 8 for Qwen4
static_assert(G >= 4 && G <= 16 && G % 4 == 0, "qsa_prompt_attn_w32: 4..16 query heads a KV head (the weight row of a cell)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && HD % 32 == 0, "qsa_prompt_attn_w32: head_dim 256");

constexpr int CSP = 32;      // cells a wave takes a step: one per lane
constexpr int VP = 4;        // p.v: cells whose V loads are in flight together
constexpr int SLICE = 32;    // K dims a lane holds in registers at a time: one 64-byte cache line

#if defined(__HIPCC__)
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));   // a 16-byte load: one v[#:#+3] operand of the asm
using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ fp16x2_t u32_to_fp16x2(uint32_t u) {
    fp16x2_t v;
    __builtin_memcpy(&v, &u, sizeof(v));
    return v;
}

__device__ __forceinline__ float w32_fdot2(fp16x2_t a, fp16x2_t b, float c) {
#if defined(__HIP_DEVICE_COMPILE__) && !(defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__))
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return fmaf((float) a[0], (float) b[0], fmaf((float) a[1], (float) b[1], c));
#endif
}

__device__ __forceinline__ void ldK(const u32x4* p, u32x4* kd) {
    asm volatile("global_load_dwordx4 %0, %4 off\n"
                 "global_load_dwordx4 %1, %4 off offset:16\n"
                 "global_load_dwordx4 %2, %4 off offset:32\n"
                 "global_load_dwordx4 %3, %4 off offset:48\n"
                 : "=&v"(kd[0]), "=&v"(kd[1]), "=&v"(kd[2]), "=&v"(kd[3])
                 : "v"(p)
                 : "memory");
}
__device__ __forceinline__ void wait_loads(u32x4* kd) {
    asm volatile("s_waitcnt vmcnt(0)" : "+v"(kd[0]), "+v"(kd[1]), "+v"(kd[2]), "+v"(kd[3]) :: "memory");
}
__device__ __forceinline__ int after(float x) {
    int z;
    asm("v_and_b32 %0, %1, 0" : "=v"(z) : "v"(x));
    return z;
}

__device__ __forceinline__ float fma_mix_lo(unsigned h2, float w, float acc) {
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(h2), "v"(w));
    return acc;
}
__device__ __forceinline__ float fma_mix_hi(unsigned h2, float w, float acc) {
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(h2), "v"(w));
    return acc;
}

__device__ __forceinline__ float shfl_xor16(float x) {
    uint32_t xi = __float_as_uint(x);
    uint32_t yi = __builtin_amdgcn_permlanex16(xi, xi, 0x76543210u, 0xfedcba98u, false, false);
    return __uint_as_float(yi);
}
__device__ __forceinline__ float wave_max_step16(float x) { return fmaxf(x, shfl_xor16(x)); }
__device__ __forceinline__ float wave_max_step8(float x) {
    asm("v_max_f32_dpp %0, %0, %0 row_ror:8" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_max_step4(float x) {
    asm("v_max_f32_dpp %0, %0, %0 dpp8:[4,5,6,7,0,1,2,3]" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_max_step2(float x) {
    asm("v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1]" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_max_step1(float x) {
    asm("v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2]" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_sum_step16(float x) { return x + shfl_xor16(x); }
__device__ __forceinline__ float wave_sum_step8(float x) {
    asm("v_add_f32_dpp %0, %0, %0 row_ror:8" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_sum_step4(float x) {
    asm("v_add_f32_dpp %0, %0, %0 dpp8:[4,5,6,7,0,1,2,3]" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_sum_step2(float x) {
    asm("v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1]" : "+v"(x));
    return x;
}
__device__ __forceinline__ float wave_sum_step1(float x) {
    asm("v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2]" : "+v"(x));
    return x;
}

template <int NWT, int MR>
struct __align__(16) SmemW32 {
    union {
        float q[G][HD];               // the KV head's query heads, fp32
        float acc[NWT][MR][HD];       // a merge round: the waves' partial outputs for MR heads
    };
    float p[NWT][CSP][G + 4];         // the step's weights, cell-major (+4 avoids bank conflicts)
    float m[NWT][G], l[NWT][G];       // the waves' running maxima and sums
};

template <int NWT, int MR>
__global__ void __launch_bounds__(NWT * 32) prompt_attn_w32_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ steps,
                                                                   int n_kv_heads, int page_size, float scale,
                                                                   float* __restrict__ attn, int cap) {
    constexpr int THREADS = NWT * 32, CSC = NWT * CSP, NSL = HD / SLICE, KPS = SLICE / 8;
    __shared__ __align__(16) SmemW32<NWT, MR> S;
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < G * HD / 4; i += THREADS)
        reinterpret_cast<float4*>(&S.q[0][0])[i] = reinterpret_cast<const float4*>(q)[i];

    auto row_of = [&](int c) -> int {
        if (c >= n || c >= cap) return -1;
        const int cell = __ldg(ids + c);
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (int) ((page * n_kv_heads + kvh) * page_size + cell % page_size) : -1;
    };
    const int c0 = warp * CSP + lane;
    int r = row_of(c0);
    float acc[G][8];
    if (lane < G) {
        for (int h = lane; h < G; h += 32) { S.m[warp][h] = -INFINITY; S.l[warp][h] = 0.0f; }
    }
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;

    auto score_slice = [&](const u32x4* kd, int qoff, float* s) {
        float sp[G];
#pragma unroll
        for (int h = 0; h < G; ++h) sp[h] = 0.0f;
        float4 qa, qb, na, nb;
        qa = *reinterpret_cast<const float4*>(&S.q[0][0] + qoff);
        qb = *reinterpret_cast<const float4*>(&S.q[0][0] + qoff + 4);
        na = *reinterpret_cast<const float4*>(&S.q[0][0] + qoff + HD);
        nb = *reinterpret_cast<const float4*>(&S.q[0][0] + qoff + HD + 4);
#pragma unroll
        for (int i = 0; i < KPS * G; ++i) {
            const int g8 = i / G, h = i % G, in = i + 2, gn = in / G, hn = in % G;
            const uint32_t kw[4] = {kd[g8][0], kd[g8][1], kd[g8][2], kd[g8][3]};
            const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kw[0]));
            const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kw[1]));
            const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kw[2]));
            const float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kw[3]));
            const float kf[8] = {k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y};
            float a = fmaf(kf[0], qa.x, sp[h]);
            a = fmaf(kf[1], qa.y, a);
            a = fmaf(kf[2], qa.z, a);
            a = fmaf(kf[3], qa.w, a);
            a = fmaf(kf[4], qb.x, a);
            a = fmaf(kf[5], qb.y, a);
            a = fmaf(kf[6], qb.z, a);
            sp[h] = fmaf(kf[7], qb.w, a);
            qa = na;
            qb = nb;
            if (in < KPS * G) {
                const int qn = hn * HD + gn * 8 + qoff + after(sp[h]);
                na = *reinterpret_cast<const float4*>(&S.q[0][0] + qn);
                nb = *reinterpret_cast<const float4*>(&S.q[0][0] + qn + 4);
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] += sp[h];
    };

    const int nsteps = n > 0 ? (n + CSC - 1) / CSC : 0;
    __syncthreads();
    for (int st = 0; st < nsteps; ++st) {
        if (st * CSC + warp * CSP >= n) break;
        const uint32_t valid = __ballot_sync(0xffffffffu, r >= 0);
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        if (r >= 0) {
            const u32x4* krow = reinterpret_cast<const u32x4*>(p.k_pool + (size_t) r * HD);
            u32x4 kd[KPS];
#pragma unroll 1
            for (int sl = 0; sl < NSL; ++sl) {
                ldK(krow + sl * KPS, kd);
                wait_loads(kd);
                score_slice(kd, sl * SLICE, s);
            }
        }
        const int rn = st + 1 < nsteps ? row_of(c0 + (st + 1) * CSC) : -1;
        float a[G], mx[G];
#pragma unroll
        for (int h = 0; h < G; ++h) a[h] = r >= 0 ? s[h] * scale : -INFINITY;
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = a[h];
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step16(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step8(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step4(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step2(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step1(mx[h]);
        float alpha[G], e[G], sum[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mo = S.m[warp][h], mn = fmaxf(mo, mx[h]);
            alpha[h] = mo == -INFINITY ? 0.0f : __expf(mo - mn);
            e[h] = a[h] == -INFINITY ? 0.0f : __expf(a[h] - mn);
            sum[h] = e[h];
            if (lane == 0) S.m[warp][h] = mn;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step16(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step8(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step4(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step2(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step1(sum[h]);
        if (lane == 0) {
#pragma unroll
            for (int h = 0; h < G; ++h) S.l[warp][h] = fmaf(S.l[warp][h], alpha[h], sum[h]);
        }
#pragma unroll
        for (int h4 = 0; h4 < G / 4; ++h4)
            *reinterpret_cast<float4*>(&S.p[warp][lane][4 * h4]) =
                make_float4(e[4 * h4], e[4 * h4 + 1], e[4 * h4 + 2], e[4 * h4 + 3]);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            if (alpha[h] != 1.0f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[h][j] *= alpha[h];
            }
        }
        __syncwarp();
        const int active = 32 - __clz(valid);
#pragma unroll 1
        for (int c = 0; c < active; c += VP) {
            u32x4 vd[VP];
#pragma unroll
            for (int j = 0; j < VP; ++j) {
                const int rc = __builtin_amdgcn_readlane(r, c + j);
                vd[j] = (u32x4) {0, 0, 0, 0};
                if (rc >= 0) vd[j] = *reinterpret_cast<const u32x4*>(p.v_pool + (size_t) rc * HD + lane * 8);
            }
#pragma unroll
            for (int j = 0; j < VP; ++j) {
                float4 w4[G / 4];
#pragma unroll
                for (int h4 = 0; h4 < G / 4; ++h4) w4[h4] = *reinterpret_cast<const float4*>(&S.p[warp][c + j][4 * h4]);
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 wx = w4[h / 4];
                    const float w = (h & 3) == 0 ? wx.x : (h & 3) == 1 ? wx.y : (h & 3) == 2 ? wx.z : wx.w;
#pragma unroll
                    for (int d = 0; d < 8; ++d) acc[h][d] = (d & 1) ? fma_mix_hi(vd[j][d >> 1], w, acc[h][d]) : fma_mix_lo(vd[j][d >> 1], w, acc[h][d]);
                }
            }
        }
        r = rn;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < G; h += MR) {
#pragma unroll
        for (int j = 0; j < MR; ++j)
#pragma unroll
            for (int d4 = 0; d4 < 2; ++d4) {
                const int d = lane * 8 + d4 * 4;
                *reinterpret_cast<float4*>(&S.acc[warp][j][d]) =
                    make_float4(acc[h + j][d4 * 4], acc[h + j][d4 * 4 + 1], acc[h + j][d4 * 4 + 2], acc[h + j][d4 * 4 + 3]);
            }
        __syncthreads();
        for (int i = t; i < MR * HD; i += THREADS) {
            const int hh = i / HD, d = i % HD;
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWT; ++w) M = fmaxf(M, S.m[w][h + hh]);
            float L = 0.0f, A = 0.0f;
#pragma unroll
            for (int w = 0; w < NWT; ++w) {
                if (S.l[w][h + hh] > 0.0f) {
                    const float wt = __expf(S.m[w][h + hh] - M);
                    L = fmaf(S.l[w][h + hh], wt, L);
                    A = fmaf(S.acc[w][hh][d], wt, A);
                }
            }
            attn[(size_t) (h + hh) * HD + d] = L > 0.0f ? A / L : 0.0f;
        }
        __syncthreads();
    }
}

template <int NWT, int MR>
bool launch_w32(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    const float scale = 1.0f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_w32_kernel<NWT, MR><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), NWT * 32, 0, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv, (int) s.page_size,
            scale, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (w32): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int NWT, int MR>
struct __align__(16) SmemFdot2 {
    union {
        uint32_t q[G][HD / 2];          // G * 128 * 4 B (fp16x2)
        float acc[NWT][MR][HD];         // merge partials
    };
    uint32_t p[NWT][CSP / 2][G];        // packed half2(P[2c], P[2c+1]) per head
    float m[NWT][G], l[NWT][G];
};

template <int NWT, int MR>
__global__ void __launch_bounds__(NWT * 32)
prompt_attn_w32_fdot2_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                             const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale,
                             float* __restrict__ attn, int cap) {
    constexpr int THREADS = NWT * 32, CSC = NWT * CSP, NSL = HD / SLICE, KPS = SLICE / 8;
    __shared__ __align__(16) SmemFdot2<NWT, MR> S;
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;

    for (int i = t; i < G * (HD / 4); i += THREADS) {
        const float4 qf = reinterpret_cast<const float4*>(q)[i];
        const __half2 h0 = __floats2half2_rn(qf.x, qf.y);
        const __half2 h1 = __floats2half2_rn(qf.z, qf.w);
        uint2 u;
        __builtin_memcpy(&u.x, &h0, 4);
        __builtin_memcpy(&u.y, &h1, 4);
        reinterpret_cast<uint2*>(&S.q[0][0])[i] = u;
    }

    auto row_of = [&](int c) -> int {
        if (c >= n || c >= cap) return -1;
        const int cell = __ldg(ids + c);
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (int) ((page * n_kv_heads + kvh) * page_size + cell % page_size) : -1;
    };
    const int c0 = warp * CSP + lane;
    int r = row_of(c0);
    float acc[G][8];
    if (lane < G) {
        for (int h = lane; h < G; h += 32) { S.m[warp][h] = -INFINITY; S.l[warp][h] = 0.0f; }
    }
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;

    auto score_slice_fp16 = [&](const u32x4* kd, int qoff_h2, float* s) {
        float sp[G];
#pragma unroll
        for (int h = 0; h < G; ++h) sp[h] = 0.0f;
        uint4 qa = *reinterpret_cast<const uint4*>(&S.q[0][0] + qoff_h2);
        uint4 na = *reinterpret_cast<const uint4*>(&S.q[0][0] + qoff_h2 + HD / 2);
#pragma unroll
        for (int i = 0; i < KPS * G; ++i) {
            const int g8 = i / G, h = i % G, in = i + 1;
            const u32x4 kw = kd[g8];
            float a = w32_fdot2(u32_to_fp16x2(kw[0]), u32_to_fp16x2(qa.x), sp[h]);
            a = w32_fdot2(u32_to_fp16x2(kw[1]), u32_to_fp16x2(qa.y), a);
            a = w32_fdot2(u32_to_fp16x2(kw[2]), u32_to_fp16x2(qa.z), a);
            sp[h] = w32_fdot2(u32_to_fp16x2(kw[3]), u32_to_fp16x2(qa.w), a);
            qa = na;
            if (in + 1 < KPS * G) {
                const int in2 = in + 1, gn2 = in2 / G, hn2 = in2 % G;
                const int qn = hn2 * (HD / 2) + gn2 * 4 + qoff_h2 + after(sp[h]);
                na = *reinterpret_cast<const uint4*>(&S.q[0][0] + qn);
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] += sp[h];
    };

    const int nsteps = n > 0 ? (n + CSC - 1) / CSC : 0;
    __syncthreads();
    for (int st = 0; st < nsteps; ++st) {
        if (st * CSC + warp * CSP >= n) break;
        const uint32_t valid = __ballot_sync(0xffffffffu, r >= 0);
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        if (r >= 0) {
            const u32x4* krow = reinterpret_cast<const u32x4*>(p.k_pool + (size_t) r * HD);
            u32x4 kd[KPS];
#pragma unroll 1
            for (int sl = 0; sl < NSL; ++sl) {
                ldK(krow + sl * KPS, kd);
                wait_loads(kd);
                score_slice_fp16(kd, sl * (SLICE / 2), s);
            }
        }
        const int rn = st + 1 < nsteps ? row_of(c0 + (st + 1) * CSC) : -1;
        float a[G], mx[G];
#pragma unroll
        for (int h = 0; h < G; ++h) a[h] = r >= 0 ? s[h] * scale : -INFINITY;
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = a[h];
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step16(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step8(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step4(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step2(mx[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) mx[h] = wave_max_step1(mx[h]);
        float alpha[G], e[G], sum[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mo = S.m[warp][h], mn = fmaxf(mo, mx[h]);
            alpha[h] = mo == -INFINITY ? 0.0f : __expf(mo - mn);
            e[h] = a[h] == -INFINITY ? 0.0f : __expf(a[h] - mn);
            sum[h] = e[h];
            if (lane == 0) S.m[warp][h] = mn;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step16(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step8(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step4(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step2(sum[h]);
#pragma unroll
        for (int h = 0; h < G; ++h) sum[h] = wave_sum_step1(sum[h]);
        if (lane == 0) {
#pragma unroll
            for (int h = 0; h < G; ++h) S.l[warp][h] = fmaf(S.l[warp][h], alpha[h], sum[h]);
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float e_partner = __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(e[h]), 0x161, 0xf, 0xf, false));
            if ((lane & 1) == 0) {
                const __half2 ph = __floats2half2_rn(e[h], e_partner);
                uint32_t pu;
                __builtin_memcpy(&pu, &ph, 4);
                S.p[warp][lane >> 1][h] = pu;
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            if (alpha[h] != 1.0f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[h][j] *= alpha[h];
            }
        }
        __syncwarp();
        const int active = 32 - __clz(valid);
#pragma unroll 1
        for (int c = 0; c < active; c += VP) {
            u32x4 vd[VP];
#pragma unroll
            for (int j = 0; j < VP; ++j) {
                const int rc = __builtin_amdgcn_readlane(r, c + j);
                vd[j] = (u32x4){0, 0, 0, 0};
                if (rc >= 0) vd[j] = *reinterpret_cast<const u32x4*>(p.v_pool + (size_t) rc * HD + lane * 8);
            }
#pragma unroll
            for (int j = 0; j < VP; j += 2) {
                const int pair_idx = (c + j) >> 1;
                uint32_t pw[G];
#pragma unroll
                for (int hg = 0; hg < G / 4; ++hg) {
                    const uint4 px = *reinterpret_cast<const uint4*>(&S.p[warp][pair_idx][hg * 4]);
                    pw[hg * 4 + 0] = px.x;
                    pw[hg * 4 + 1] = px.y;
                    pw[hg * 4 + 2] = px.z;
                    pw[hg * 4 + 3] = px.w;
                }
                fp16x2_t vp[8];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t au = vd[j][w];
                    const uint32_t bu = vd[j + 1][w];
                    vp[2 * w + 0] = u32_to_fp16x2(__builtin_amdgcn_perm(bu, au, 0x05040100u));
                    vp[2 * w + 1] = u32_to_fp16x2(__builtin_amdgcn_perm(bu, au, 0x07060302u));
                }
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const fp16x2_t wh2 = u32_to_fp16x2(pw[h]);
#pragma unroll
                    for (int d = 0; d < 8; ++d) acc[h][d] = w32_fdot2(vp[d], wh2, acc[h][d]);
                }
            }
        }
        r = rn;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < G; h += MR) {
#pragma unroll
        for (int j = 0; j < MR; ++j)
#pragma unroll
            for (int d4 = 0; d4 < 2; ++d4) {
                const int d = lane * 8 + d4 * 4;
                *reinterpret_cast<float4*>(&S.acc[warp][j][d]) =
                    make_float4(acc[h + j][d4 * 4], acc[h + j][d4 * 4 + 1], acc[h + j][d4 * 4 + 2], acc[h + j][d4 * 4 + 3]);
            }
        __syncthreads();
        for (int i = t; i < MR * HD; i += THREADS) {
            const int hh = i / HD, d = i % HD;
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWT; ++w) M = fmaxf(M, S.m[w][h + hh]);
            float L = 0.0f, A = 0.0f;
#pragma unroll
            for (int w = 0; w < NWT; ++w) {
                if (S.l[w][h + hh] > 0.0f) {
                    const float wt = __expf(S.m[w][h + hh] - M);
                    L = fmaf(S.l[w][h + hh], wt, L);
                    A = fmaf(S.acc[w][hh][d], wt, A);
                }
            }
            attn[(size_t) (h + hh) * HD + d] = L > 0.0f ? A / L : 0.0f;
        }
        __syncthreads();
    }
}

template <int NWT, int MR>
bool launch_w32_fdot2(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                      const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    const float scale = 1.0f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_w32_fdot2_kernel<NWT, MR><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), NWT * 32, 0, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv, (int) s.page_size,
            scale, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (w32_fdot2): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool hip_wave32_pattn_device() {
    static const bool disabled = [] {
        const char* no = std::getenv("STRATA_NO_WAVE32_PATTN");
        return no != nullptr && no[0] != '\0' && std::strcmp(no, "0") != 0;
    }();
    if (disabled) return false;
    static int wave_dev[64] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return false; }
    if (wave_dev[dev] == 0) {
        int wave = 0;
        if (hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, dev) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        wave_dev[dev] = wave;
    }
    return wave_dev[dev] == 32;
}
#endif

}  // namespace

bool qsa_prompt_attn_batch_w32(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                               int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
#if defined(__HIPCC__)
    if (n_q <= 0) return true;
    if (!hip_wave32_pattn_device()) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    const bool pure_fp16 = pools.k_pool && pools.v_pool && !qsa_pools_fp8(pools) &&
                           !pools.k_q && !pools.v_q && !pools.k_q4 && !pools.v_q4;
    if (!pure_fp16) return false;
    static const bool fdot2_on = [] {
        const char* v = std::getenv("STRATA_W32_FDOT2");
        return v == nullptr || v[0] != '0';
    }();
    if (fdot2_on) return launch_w32_fdot2<8, 1>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
    return launch_w32<8, 2>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
