// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna2_q5k.cu - opt-in (STRATA_RDNA2_Q5K=1) Q5_K x q8_1 decode GEMV for RDNA2 (gfx103x, wave32),
// written for the small-K dense projections of Qwen4-35B-A3B (n_embd 2048: GDN qkv 2048 -> 8192 and gate 2048 -> 4096,
// eight 256-value super-blocks a row).
//
// Layout: one wave per row (R rows per wave, interleaved so a lane has R super-blocks in flight), 4 lanes per
// super-block, lane q of a super-block owning elements [8q, 8q + 8) of all 8 sub-blocks. A lane reads the 16-byte
// header (d, dmin, scales) as one load, its 8 high-bit bytes and its 4 x 8 low-nibble bytes as 64-bit loads; the
// activation fragment and its byte sum (the dmin term) are read once per (sub-block, column) and reused for the R rows.
// The wave's 32 partial sums are added with the DPP butterfly.
//
// NOT bitwise the default kernel (another summation order: per lane over 8 sub-blocks, then a 32-lane butterfly);
// deterministic (a fixed order), and every column is bitwise a one-column call (columns do not interact).
// STRATA_RDNA2_Q5K_CHECK=1 compares every call against the default kernel and prints the largest relative difference.
// STRATA_RDNA2_Q5K=1 enables on discrete RDNA2 devices (gfx1030/gfx1031/gfx1032) per device; =2 forces on any wave32 HIP device.
#include "strata/kernels/gfx_arch.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {

bool rdna2_q5k_enabled();
bool rdna2_q5k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {
struct Q81r2 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81r2) == 36);
constexpr int QK5 = 256, BB5 = 176;

__device__ __forceinline__ float r2_wsum32(float v) {
#define STRATA_R2DPP(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_R2DPP(v, 0x161);
    v += STRATA_R2DPP(v, 0x162);
    v += STRATA_R2DPP(v, 0x164);
    v += STRATA_R2DPP(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_R2DPP
    return v;
}
__device__ __forceinline__ int r2_dot4(int a, int b, int acc) { return __dp4a(a, b, acc); }

template <int NC, int R>
__global__ void __launch_bounds__(256) rdna2_q5k_kernel(const uint8_t* __restrict__ w, const Q81r2* __restrict__ x,
                                                        float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R;
    if (row0 >= n_out) return;
    const int nsb = n_in / QK5, xs = n_in / 32;
    const int q = lane & 3;
    float acc[NC][R];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[c][r] = 0.0f;
    for (int sb = lane >> 2; sb < nsb; sb += 8) {
        uint4 hd[R];
        uint2 qh[R], ql[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r < n_out ? row0 + r : n_out - 1;   // a short last wave re-reads a valid row
            const uint8_t* b = w + ((size_t) row * nsb + sb) * BB5;
            hd[r] = *reinterpret_cast<const uint4*>(b);
            qh[r] = *reinterpret_cast<const uint2*>(b + 16 + 8 * q);
#pragma unroll
            for (int k = 0; k < 4; ++k) ql[r][k] = *reinterpret_cast<const uint2*>(b + 48 + 32 * k + 8 * q);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int a0[NC], a1[NC], s2[NC];
            float d8[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81r2* xb = x + (size_t) c * xs + sb * 8 + j;
                const int* qa = reinterpret_cast<const int*>(xb->qs) + 2 * q;
                a0[c] = qa[0];
                a1[c] = qa[1];
                d8[c] = __low2float(xb->ds);
                s2[c] = r2_dot4(0x01010101, a0[c], r2_dot4(0x01010101, a1[c], 0));
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                auto sb8 = [&](int k) -> int {
                    const uint32_t wd = k < 4 ? hd[r].y : (k < 8 ? hd[r].z : hd[r].w);
                    return (int) ((wd >> (8 * (k & 3))) & 0xffu);
                };
                int sc, m;
                if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
                else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
                const half2 dmh = *reinterpret_cast<const half2*>(&hd[r].x);
                const float2 dm = __half22float2(dmh);
                const float f1 = dm.x * (float) sc, f2 = dm.y * (float) m;
                const int ns = 4 * (j & 1);
                const int v0 = (int) (((ql[r][j >> 1].x >> ns) & 0x0f0f0f0fu) | (((qh[r].x >> j) & 0x01010101u) << 4));
                const int v1 = (int) (((ql[r][j >> 1].y >> ns) & 0x0f0f0f0fu) | (((qh[r].y >> j) & 0x01010101u) << 4));
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int s1 = r2_dot4(v0, a0[c], r2_dot4(v1, a1[c], 0));
                    acc[c][r] = fmaf(d8[c], f1 * (float) s1 - f2 * (float) s2[c], acc[c][r]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v = r2_wsum32(acc[c][r]);
            if (lane == 0 && row0 + r < n_out) y[(size_t) c * n_out + row0 + r] = v;
        }
}

template <int R>
void r2_launch(const uint8_t* w, const Q81r2* x, float* y, int n_in, int n_out, int nc, cudaStream_t s) {
    const unsigned blocks = (unsigned) ((n_out + 8 * R - 1) / (8 * R));
    switch (nc) {
        case 1: rdna2_q5k_kernel<1, R><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out); break;
        case 2: rdna2_q5k_kernel<2, R><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out); break;
        case 3: rdna2_q5k_kernel<3, R><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out); break;
        default: rdna2_q5k_kernel<4, R><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out); break;
    }
}

int rdna2_q5k_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_RDNA2_Q5K");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return mode;
}

bool arch_is_discrete_rdna2() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                   gfx_arch_is_discrete_rdna2(p.gcnArchName)) ? 2 : 1;
    }
    return ok[dev] == 2;
}
}  // namespace

bool rdna2_q5k_enabled() {
    const int mode = rdna2_q5k_mode();
    if (mode == 0) return false;
    if (mode == 2) return true;
    return arch_is_discrete_rdna2();
}

bool rdna2_q5k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna2_q5k_enabled() || n_in % QK5 != 0 || n_in > 4096 || ncols < 1 || n_out <= 0) return false;
    static const int rows = [] {
        const char* v = std::getenv("STRATA_RDNA2_Q5K_R");
        const int r = v ? std::atoi(v) : 2;
        return r == 1 || r == 4 ? r : 2;
    }();
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* x = static_cast<const Q81r2*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 4) {
        const int nc = ncols - c0 < 4 ? ncols - c0 : 4;
        if (rows == 1) r2_launch<1>(wb, x + (size_t) c0 * xs, y + (size_t) c0 * n_out, n_in, n_out, nc, s);
        else if (rows == 4) r2_launch<4>(wb, x + (size_t) c0 * xs, y + (size_t) c0 * n_out, n_in, n_out, nc, s);
        else r2_launch<2>(wb, x + (size_t) c0 * xs, y + (size_t) c0 * n_out, n_in, n_out, nc, s);
    }
    return true;
}
#else
bool rdna2_q5k_enabled() { return false; }
bool rdna2_q5k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
#endif

}  // namespace strata::kernels
