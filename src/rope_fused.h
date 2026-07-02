#pragma once
// ============================================================================
// AccESM — Fused RoPE (Rotary Position Embedding) kernel for AVX-512
//
// Implements the same math as esm.rotary_embedding.apply_rotary_pos_emb, but
// as a single dispatch so we skip the Python eager overhead
// (mul/cat/neg/chunk/add shows ~5-7% of CPU time in a packed forward pass).
//
// Layout assumptions:
//   Q, K: [BH, T, D]  row-major FP32 contiguous, where D = head_dim
//   inv_freq: [D/2]   FP32, inv_freq[c] = 1 / 10000^(2c/D)
//   position_ids: [T] int64
//
// Math (per token t, head bh, channel c ∈ [0, D/2)):
//   theta = position_ids[t] * inv_freq[c]
//   co = cos(theta), si = sin(theta)
//   y[bh,t,c]       = x[bh,t,c]       * co - x[bh,t,c+D/2] * si
//   y[bh,t,c+D/2]   = x[bh,t,c+D/2]   * co + x[bh,t,c]     * si
//
// With D=64 we have 32 (c, c+D/2) pairs per token. AVX-512 can process 16
// pairs at a time (one __m512 vector per half).
// ============================================================================

#include <immintrin.h>
#include <cstdint>
#include <cmath>

// Fill cos_table[T, D/2] and sin_table[T, D/2] for a given position sequence.
// Uses libm (std::cos / std::sin); T is at most a few thousand so this is
// negligible vs the matmul work, and libm produces < 1 ULP while our
// downstream use only needs fp32-rounded values.
static inline void rope_fill_cos_sin_tables(
    const int64_t* __restrict__ position_ids,
    const float*   __restrict__ inv_freq,
    float*         __restrict__ cos_table,
    float*         __restrict__ sin_table,
    int T, int D_half)
{
    // Match PyTorch's eager RoPE: theta = (pos_fp32 * inv_freq_fp32) computed
    // in fp32, then cosf/sinf at fp32.  This keeps us bit-compatible with the
    // original ``_segment_rotary`` path and its fp32 accumulator.
    for (int t = 0; t < T; ++t) {
        const float pos = (float)position_ids[t];
        float* co_row = cos_table + (int64_t)t * D_half;
        float* si_row = sin_table + (int64_t)t * D_half;
        for (int c = 0; c < D_half; ++c) {
            const float theta = pos * inv_freq[c];
            co_row[c] = std::cos(theta);
            si_row[c] = std::sin(theta);
        }
    }
}

// Apply RoPE to a single [D] row of Q or K for token t, given its cos/sin row.
// D_half is head_dim/2; we handle D_half in chunks of 16 floats.
static inline void rope_apply_row_avx512(
    const float* __restrict__ x_in,   // [D]
    float*       __restrict__ x_out,  // [D] (may equal x_in for in-place)
    const float* __restrict__ co_row, // [D_half]
    const float* __restrict__ si_row, // [D_half]
    int D_half)
{
    int c = 0;
    for (; c + 16 <= D_half; c += 16) {
        __m512 x_lo = _mm512_loadu_ps(x_in + c);
        __m512 x_hi = _mm512_loadu_ps(x_in + c + D_half);
        __m512 co   = _mm512_loadu_ps(co_row + c);
        __m512 si   = _mm512_loadu_ps(si_row + c);

        // y_lo = x_lo * co - x_hi * si
        __m512 y_lo = _mm512_fmsub_ps(x_lo, co, _mm512_mul_ps(x_hi, si));
        // y_hi = x_hi * co + x_lo * si
        __m512 y_hi = _mm512_fmadd_ps(x_hi, co, _mm512_mul_ps(x_lo, si));

        _mm512_storeu_ps(x_out + c, y_lo);
        _mm512_storeu_ps(x_out + c + D_half, y_hi);
    }
    // Scalar tail for D_half not a multiple of 16 (ESM head_dim=64 means
    // D_half=32 so this branch is normally dead, but keep it correct).
    for (; c < D_half; ++c) {
        const float x_lo = x_in[c];
        const float x_hi = x_in[c + D_half];
        const float co   = co_row[c];
        const float si   = si_row[c];
        x_out[c]          = x_lo * co - x_hi * si;
        x_out[c + D_half] = x_hi * co + x_lo * si;
    }
}

// Apply RoPE to Q and K tensors of shape [BH, T, D], writing into out_q / out_k.
// Cos / sin tables must already be filled (see rope_fill_cos_sin_tables).
//
// The outer parallelism runs over (bh * T) work items so we reuse the caller's
// OpenMP region; this function is single-threaded.
static inline void rope_apply_qk(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    float*       __restrict__ out_q,
    float*       __restrict__ out_k,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int BH, int T, int D_half)
{
    const int D = D_half * 2;
    for (int bh = 0; bh < BH; ++bh) {
        for (int t = 0; t < T; ++t) {
            const float* co_row = cos_table + (int64_t)t * D_half;
            const float* si_row = sin_table + (int64_t)t * D_half;
            const int64_t off = ((int64_t)bh * T + t) * D;
            rope_apply_row_avx512(Q + off, out_q + off, co_row, si_row, D_half);
            rope_apply_row_avx512(K + off, out_k + off, co_row, si_row, D_half);
        }
    }
}
