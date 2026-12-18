// STRATA_DP4A(a, b, c): the signed four-lane byte dot product with an int32 accumulator, for device code, plus strata_spin_pause().
//
//   STRATA_DP4A(a, b, c) == c + sum over k = 0..3 of (signed byte k of a) * (signed byte k of b), modulo 2^32.
//
// Where the hardware has the instruction (CUDA compute capability >= 6.1, and HIP through hip_compat) it is __dp4a.  Below 6.1 the
// same value is formed in registers: each operand byte is sign-extended, multiplied, and the four products are added to c.  The
// operands are plain values, so a and b may be the same register and c may share a register with either of them.
//
#pragma once

#include <cstdint>

#if defined(STRATA_HIP_GFX906) || defined(__HIPCC__)
#include <cuda_runtime.h>   // the HIP compat layer: __dp4a, __nanosleep
#endif
#if defined(__HIPCC__) || defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 610)

// Software form for sm_60 and older: four chained PTX `vmad` instructions, one per byte lane.  vmad with the .s32 types and a byte
// selector (.b0 .. .b3) sign-extends the selected bytes of both sources, multiplies, and adds the third operand modulo 2^32 (no .sat).
// Each lane is its own single-instruction asm statement, so an output register may share a register with any input without harm.
__device__ __forceinline__ int strata_dp4a(const int a, const int b, const int c) {
    int r;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    asm("vmad.s32.s32.s32 %0, %1.b1, %2.b1, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    asm("vmad.s32.s32.s32 %0, %1.b2, %2.b2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    asm("vmad.s32.s32.s32 %0, %1.b3, %2.b3, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    return r;
}
#define STRATA_DP4A(a, b, c) strata_dp4a((a), (b), (c))

#else

#define STRATA_DP4A(a, b, c) __dp4a((a), (b), (c))

#endif

#if defined(__HIPCC__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
                           defined(__gfx906__)  || defined(__gfx908__)  || defined(__gfx90a__)  || \
                           defined(__gfx940__)  || defined(__gfx941__)  || defined(__gfx942__)  || \
                           defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
                           defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
                           defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_HIP_NATIVE_FDOT2 1
#else
#define STRATA_HIP_NATIVE_FDOT2 0
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
/// Bit-exact FP16 scale product __half2float(dw) * __low2float(ds) via v_dot2_f32_f16 on RDNA2+.
__device__ __forceinline__ float strata_scale_mul_f16(const half dw, const half2 ds) {
#if STRATA_HIP_NATIVE_FDOT2
    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
    const uint32_t w_u32 = (uint32_t) __half_as_ushort(dw);
    const uint32_t x_u32 = __builtin_bit_cast(uint32_t, ds) & 0x0000FFFFu;
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, w_u32),
                                  __builtin_bit_cast(f16x2_t, x_u32), 0.0f, false);
#else
    return __half2float(dw) * __low2float(ds);
#endif
}

/// Bit-exact 2-way FP16 dot: float(a.x)*float(b.x) + float(a.y)*float(b.y) + c via v_dot2_f32_f16.
__device__ __forceinline__ float strata_dot2_f32_f16(const half2 a, const half2 b, const float c = 0.0f) {
#if STRATA_HIP_NATIVE_FDOT2
    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, a),
                                  __builtin_bit_cast(f16x2_t, b), c, false);
#else
    const float2 af = __half22float2(a);
    const float2 bf = __half22float2(b);
    return af.x * bf.x + af.y * bf.y + c;
#endif
}
#endif

// Yield the thread while a flag is polled.  Below compute capability 7.0 there is no sleep instruction and a plain spin is correct.
__device__ __forceinline__ void strata_spin_pause() {
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700))
    __nanosleep(100);   // every target but CUDA below 7.0 (HIP's compat layer has __nanosleep too)
#endif
}
