#pragma once
// ============================================================================
// AccESM — Fused QKV split + permute + RoPE
//
// Replaces the Python eager chain
//     q, k, v = qkv.view(T, B, 3, H, D).unbind(dim=2)
//     q = q.permute(1, 2, 0, 3).reshape(B*H, T, D)   # (3 dispatches)
//     k = k.permute(...); v = v.permute(...)
//     q, k = _segment_rotary(q, k, inv_freq, pos)    # (1 dispatch, already C++)
// with a single C++ call:
//     q, k, v = fused_qkv_split_rope(qkv, inv_freq, pos, H, D)
// where qkv is the raw output of the QKV linear, shape [T, 1, 3*H*D] for the
// bsz=1 fastpath used by the packed runtime.
//
// Outputs:
//   Q, K, V: each [H, T, D] row-major FP32 contiguous.
// For Q and K we apply RoPE in the same pass so the input rows are streamed
// exactly once. V is a straight gather copy.
// ============================================================================

#include <immintrin.h>
#include <cstdint>
#include <cmath>

#include "rope_fused.h"

// ---- helpers ----------------------------------------------------------------

// Copy (gather+reorder) a D-element row from qkv[(t, 0, s, h)] to out[h, t].
// Used for V (no RoPE).
static inline void qkv_copy_row(
    const float* __restrict__ src,   // points at qkv[(t,0,s,h,0)]
    float*       __restrict__ dst,   // points at out[(h,t,0)]
    int D)
{
    int c = 0;
    for (; c + 16 <= D; c += 16) {
        __m512 v = _mm512_loadu_ps(src + c);
        _mm512_storeu_ps(dst + c, v);
    }
    for (; c < D; ++c) dst[c] = src[c];
}

// ---- main kernel -----------------------------------------------------------

static inline void fused_qkv_split_rope_kernel(
    const float* __restrict__ qkv_in,     // [T, 1, 3, H, D] contiguous
    float*       __restrict__ Q_out,      // [H, T, D]
    float*       __restrict__ K_out,      // [H, T, D]
    float*       __restrict__ V_out,      // [H, T, D]
    const float* __restrict__ cos_table,  // [T, D/2]
    const float* __restrict__ sin_table,  // [T, D/2]
    int T, int H, int D)
{
    const int D_half  = D / 2;
    const int stride_t = 3 * H * D;     // qkv row stride in elements per t
    const int stride_s = H * D;         // step between Q / K / V along dim 2
    const int total = H * T;

    #pragma omp for schedule(static)
    for (int idx = 0; idx < total; ++idx) {
        const int h = idx / T;
        const int t = idx % T;

        const float* src_q = qkv_in + (int64_t)t * stride_t + 0 * stride_s + h * D;
        const float* src_k = qkv_in + (int64_t)t * stride_t + 1 * stride_s + h * D;
        const float* src_v = qkv_in + (int64_t)t * stride_t + 2 * stride_s + h * D;

        float* dst_q = Q_out + ((int64_t)h * T + t) * D;
        float* dst_k = K_out + ((int64_t)h * T + t) * D;
        float* dst_v = V_out + ((int64_t)h * T + t) * D;

        const float* co_row = cos_table + (int64_t)t * D_half;
        const float* si_row = sin_table + (int64_t)t * D_half;

        rope_apply_row_avx512(src_q, dst_q, co_row, si_row, D_half);
        rope_apply_row_avx512(src_k, dst_k, co_row, si_row, D_half);
        qkv_copy_row(src_v, dst_v, D);
    }
}
