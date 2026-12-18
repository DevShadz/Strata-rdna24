// src/prefill/dense_i8.h - E947 (opt-in STRATA_DENSE_I8=1, HIP gfx103x): the dense prompt GEMM as W8A8 int8.
#pragma once

#include <cstdint>

/// The per-Gemm buffers of the int8 path (activations in int8 and the two scale vectors), grown as needed.
struct StrataDenseI8Buf {
    int8_t* xq = nullptr;
    int64_t xq_bytes = 0;
    float* sx = nullptr;   // per token
    float* sw = nullptr;   // per weight row
    int64_t sx_n = 0, sw_n = 0;
    float* ref = nullptr;   // STRATA_DENSE_I8_CHECK: the FP16 reference rows (as half)
    int64_t ref_bytes = 0;
    int dev = -1;
};

/// E957 (STRATA_DENSE_I8_UPMIX=1): kept for struct layout compatibility in upmix=nullptr callers.
struct StrataUpmixArgs {
    const float* R = nullptr;
    const float* rs = nullptr;
    const float* w = nullptr;
    float* mixed = nullptr;
    uint16_t* mixed16 = nullptr;
    uint16_t* mixed_h = nullptr;
    int64_t n_embd = 0;
};
bool strata_dense_i8_upmix_on();

/// STRATA_DENSE_I8 read once: 0 off, 1 discrete RDNA2 only, 2 force on any wave32 HIP card.
int strata_dense_i8_mode();

/// Y (as FP16, row stride 2 * ldy halves) = X . W^T with W8A8: W is the FP16 weight the caller has just written into its
/// scratch (N x K, stride K) and is OVERWRITTEN in place by its int8 form (each row's first K bytes, row stride 2K bytes);
/// X (T x K FP16, stride K) is quantized per token into buf.
bool strata_dense_i8_f16o(const uint16_t* X, uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                          StrataDenseI8Buf& buf, void* stream, bool f32o = false, const StrataUpmixArgs* upmix = nullptr);
/// STRATA_DENSE_I8_F32O=1 (E956; prints its line once).
bool strata_dense_i8_f32o_on();

/// STRATA_DENSE_I8_CHECK=N: the first N products are compared (0: none). Counts the calls process-wide.
bool strata_dense_i8_check_take(int64_t& index);
/// After strata_dense_i8_f16o: compare Y's first rows (stride 2 * ldy halves) against ref (rows x N, stride N) and print.
void strata_dense_i8_check_report(int64_t index, const uint16_t* ref, const float* Y, int64_t rows, int64_t T, int64_t N,
                                  int64_t K, int64_t ldy, void* stream);
/// The FP16 reference buffer of STRATA_DENSE_I8_CHECK (grown; nullptr: no memory).
uint16_t* strata_dense_i8_ref(StrataDenseI8Buf& buf, int64_t bytes, void* stream);
void strata_dense_i8_free(StrataDenseI8Buf& buf);
