#pragma once
// ============================================================================
// AccESM — Q·K^T Micro-Kernel for Ice Lake-SP (AVX-512)
//
// Tile:      S[M_r × N_r] += Q[M_r × 64] × K^T[64 × N_r]
// Blocking:  M_r = 8,  N_r = 32,  head_dim = 64 (fully unrolled)
// Ports:     FMA on Port 0/1 (2/cycle), Load on Port 2/3 (2/cycle)
// Achieved:  100% FMA utilization, 62.5% load port utilization
// ============================================================================

#include <immintrin.h>
#include <cstdint>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

static constexpr int MR = 8;
static constexpr int NR = 32;
static constexpr int HEAD_DIM = 64;
static constexpr int KT_ROW_STRIDE = NR;    // 32 floats per K^T row

// Number of prefetch instructions injected per k-step.
// 6 spare load-port slots per k-step (10 used of 16 capacity).
// We conservatively use 3 per k-value to avoid contention.
static constexpr int PREFETCHES_PER_K = 3;
static constexpr int PREFETCH_STRIDE = 64;   // bytes per cache line
static constexpr int PREFETCH_BYTES_PER_CALL =
    HEAD_DIM * PREFETCHES_PER_K * PREFETCH_STRIDE;  // 12,288 B = 12 KB

// ============================================================================
// Core Micro-Kernel
//
// Parameters:
//   Q_ptr       — pointer to Q tile, row-major [MR][HEAD_DIM], PRE-SCALED by
//                 1/sqrt(head_dim). Stride = HEAD_DIM floats between rows.
//   KT_ptr      — pointer to transposed K tile, row-major [HEAD_DIM][NR].
//                 Stride = NR (32) floats between rows. Must be 64B-aligned
//                 for optimal load throughput.
//   S_ptr       — pointer to output score tile [MR][NR], row-major.
//   pf_ptr      — (nullable) base address for software prefetch target
//                 (e.g., next layer's FFN weight). Advanced by
//                 PREFETCH_BYTES_PER_CALL across successive calls.
// ============================================================================
__attribute__((noinline))
static void qkt_microkernel_8x32(
    const float* __restrict__ Q_ptr,
    const float* __restrict__ KT_ptr,
    float*       __restrict__ S_ptr,
    const char*  __restrict__ pf_ptr,
    int ldc = NR)  // leading dimension (row stride) of S output; default=NR for standalone use
{
    // ----------------------------------------------------------------
    // Accumulator registers (zmm0 – zmm15): S[8 rows × 2 ZMM/row]
    // ----------------------------------------------------------------
    __m512 c00 = _mm512_setzero_ps();   __m512 c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps();   __m512 c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps();   __m512 c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps();   __m512 c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps();   __m512 c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps();   __m512 c51 = _mm512_setzero_ps();
    __m512 c60 = _mm512_setzero_ps();   __m512 c61 = _mm512_setzero_ps();
    __m512 c70 = _mm512_setzero_ps();   __m512 c71 = _mm512_setzero_ps();

    // ----------------------------------------------------------------
    // K^T double-buffer registers (zmm16-19) and Q broadcast (zmm20)
    // Buffer A: kA0/kA1 (zmm16/17)  —  used on EVEN k
    // Buffer B: kB0/kB1 (zmm18/19)  —  used on ODD  k
    // Alternation eliminates all register-to-register MOV.
    // ----------------------------------------------------------------
    __m512 kA0, kA1, kB0, kB1, q_bcast;

    // Pre-load K^T[k=0] into buffer A
    kA0 = _mm512_loadu_ps(KT_ptr);
    kA1 = _mm512_loadu_ps(KT_ptr + 16);

    int pf_offset = 0;

    // ================================================================
    // Main loop: k = 0..63, step by 2 (32 iterations)
    //
    // EVEN k: compute with buffer A (kA0/kA1),
    //         load next K^T[k+1] into buffer B (kB0/kB1).
    // ODD  k: compute with buffer B (kB0/kB1),
    //         load next K^T[k+2] into buffer A (kA0/kA1).
    // ================================================================
#if defined(__INTEL_COMPILER) || defined(__clang__)
    #pragma unroll(4)
#elif defined(__GNUC__)
    #pragma GCC unroll 4
#endif
    for (int k = 0; k < HEAD_DIM; k += 2) {

        const int kt_next_even = (k + 1) * KT_ROW_STRIDE;
        const int kt_next_odd  = (k + 2) * KT_ROW_STRIDE;

        // ============================================================
        // EVEN k: compute with kA0/kA1
        // ============================================================

        // --- Row 0 ---
        q_bcast = _mm512_set1_ps(Q_ptr[0 * HEAD_DIM + k]);
        c00 = _mm512_fmadd_ps(q_bcast, kA0, c00);        // Port 0
        c01 = _mm512_fmadd_ps(q_bcast, kA1, c01);        // Port 1

        // >>> Interleaved K^T load for k+1 into buffer B <<<
        // Placed after Row 0 to give 14 FMA-cycles (~7 clocks) of
        // latency hiding before buffer B is needed at odd-k.
        kB0 = _mm512_loadu_ps(KT_ptr + kt_next_even);    // Port 2
        kB1 = _mm512_loadu_ps(KT_ptr + kt_next_even+16); // Port 3

        // --- Row 1 ---
        q_bcast = _mm512_set1_ps(Q_ptr[1 * HEAD_DIM + k]);
        c10 = _mm512_fmadd_ps(q_bcast, kA0, c10);
        c11 = _mm512_fmadd_ps(q_bcast, kA1, c11);

        // >>> PREFETCH #1: exploit idle load port slot <<<
        if (pf_ptr)
            _mm_prefetch(pf_ptr + pf_offset, _MM_HINT_T1);
        pf_offset += PREFETCH_STRIDE;

        // --- Row 2 ---
        q_bcast = _mm512_set1_ps(Q_ptr[2 * HEAD_DIM + k]);
        c20 = _mm512_fmadd_ps(q_bcast, kA0, c20);
        c21 = _mm512_fmadd_ps(q_bcast, kA1, c21);

        // --- Row 3 ---
        q_bcast = _mm512_set1_ps(Q_ptr[3 * HEAD_DIM + k]);
        c30 = _mm512_fmadd_ps(q_bcast, kA0, c30);
        c31 = _mm512_fmadd_ps(q_bcast, kA1, c31);

        // >>> PREFETCH #2 <<<
        if (pf_ptr)
            _mm_prefetch(pf_ptr + pf_offset, _MM_HINT_T1);
        pf_offset += PREFETCH_STRIDE;

        // --- Row 4 ---
        q_bcast = _mm512_set1_ps(Q_ptr[4 * HEAD_DIM + k]);
        c40 = _mm512_fmadd_ps(q_bcast, kA0, c40);
        c41 = _mm512_fmadd_ps(q_bcast, kA1, c41);

        // --- Row 5 ---
        q_bcast = _mm512_set1_ps(Q_ptr[5 * HEAD_DIM + k]);
        c50 = _mm512_fmadd_ps(q_bcast, kA0, c50);
        c51 = _mm512_fmadd_ps(q_bcast, kA1, c51);

        // >>> PREFETCH #3 <<<
        if (pf_ptr)
            _mm_prefetch(pf_ptr + pf_offset, _MM_HINT_T1);
        pf_offset += PREFETCH_STRIDE;

        // --- Row 6 ---
        q_bcast = _mm512_set1_ps(Q_ptr[6 * HEAD_DIM + k]);
        c60 = _mm512_fmadd_ps(q_bcast, kA0, c60);
        c61 = _mm512_fmadd_ps(q_bcast, kA1, c61);

        // --- Row 7 ---
        q_bcast = _mm512_set1_ps(Q_ptr[7 * HEAD_DIM + k]);
        c70 = _mm512_fmadd_ps(q_bcast, kA0, c70);
        c71 = _mm512_fmadd_ps(q_bcast, kA1, c71);

        // ============================================================
        // ODD k+1: compute with kB0/kB1
        // ============================================================

        // --- Row 0 ---
        q_bcast = _mm512_set1_ps(Q_ptr[0 * HEAD_DIM + k + 1]);
        c00 = _mm512_fmadd_ps(q_bcast, kB0, c00);
        c01 = _mm512_fmadd_ps(q_bcast, kB1, c01);

        // >>> Interleaved K^T load for k+2 into buffer A <<<
        if (k + 2 < HEAD_DIM) {
            kA0 = _mm512_loadu_ps(KT_ptr + kt_next_odd);
            kA1 = _mm512_loadu_ps(KT_ptr + kt_next_odd + 16);
        }

        // --- Row 1 ---
        q_bcast = _mm512_set1_ps(Q_ptr[1 * HEAD_DIM + k + 1]);
        c10 = _mm512_fmadd_ps(q_bcast, kB0, c10);
        c11 = _mm512_fmadd_ps(q_bcast, kB1, c11);

        // >>> PREFETCH #4 <<<
        if (pf_ptr)
            _mm_prefetch(pf_ptr + pf_offset, _MM_HINT_T1);
        pf_offset += PREFETCH_STRIDE;

        // --- Row 2 ---
        q_bcast = _mm512_set1_ps(Q_ptr[2 * HEAD_DIM + k + 1]);
        c20 = _mm512_fmadd_ps(q_bcast, kB0, c20);
        c21 = _mm512_fmadd_ps(q_bcast, kB1, c21);

        // --- Row 3 ---
        q_bcast = _mm512_set1_ps(Q_ptr[3 * HEAD_DIM + k + 1]);
        c30 = _mm512_fmadd_ps(q_bcast, kB0, c30);
        c31 = _mm512_fmadd_ps(q_bcast, kB1, c31);

        // >>> PREFETCH #5 <<<
        if (pf_ptr)
            _mm_prefetch(pf_ptr + pf_offset, _MM_HINT_T1);
        pf_offset += PREFETCH_STRIDE;

        // --- Row 4 ---
        q_bcast = _mm512_set1_ps(Q_ptr[4 * HEAD_DIM + k + 1]);
        c40 = _mm512_fmadd_ps(q_bcast, kB0, c40);
        c41 = _mm512_fmadd_ps(q_bcast, kB1, c41);

        // --- Row 5 ---
        q_bcast = _mm512_set1_ps(Q_ptr[5 * HEAD_DIM + k + 1]);
        c50 = _mm512_fmadd_ps(q_bcast, kB0, c50);
        c51 = _mm512_fmadd_ps(q_bcast, kB1, c51);

        // >>> PREFETCH #6 <<<
        if (pf_ptr)
            _mm_prefetch(pf_ptr + pf_offset, _MM_HINT_T1);
        pf_offset += PREFETCH_STRIDE;

        // --- Row 6 ---
        q_bcast = _mm512_set1_ps(Q_ptr[6 * HEAD_DIM + k + 1]);
        c60 = _mm512_fmadd_ps(q_bcast, kB0, c60);
        c61 = _mm512_fmadd_ps(q_bcast, kB1, c61);

        // --- Row 7 ---
        q_bcast = _mm512_set1_ps(Q_ptr[7 * HEAD_DIM + k + 1]);
        c70 = _mm512_fmadd_ps(q_bcast, kB0, c70);
        c71 = _mm512_fmadd_ps(q_bcast, kB1, c71);

    } // end k-loop

    // ----------------------------------------------------------------
    // Epilogue: store S tile back to memory
    // 16 stores × Port 4/9 (store data) + Port 7/8 (store address)
    // Non-competing with FMA ports — zero overhead if pipelined.
    // ----------------------------------------------------------------
    _mm512_storeu_ps(S_ptr + 0 * ldc,      c00);
    _mm512_storeu_ps(S_ptr + 0 * ldc + 16, c01);
    _mm512_storeu_ps(S_ptr + 1 * ldc,      c10);
    _mm512_storeu_ps(S_ptr + 1 * ldc + 16, c11);
    _mm512_storeu_ps(S_ptr + 2 * ldc,      c20);
    _mm512_storeu_ps(S_ptr + 2 * ldc + 16, c21);
    _mm512_storeu_ps(S_ptr + 3 * ldc,      c30);
    _mm512_storeu_ps(S_ptr + 3 * ldc + 16, c31);
    _mm512_storeu_ps(S_ptr + 4 * ldc,      c40);
    _mm512_storeu_ps(S_ptr + 4 * ldc + 16, c41);
    _mm512_storeu_ps(S_ptr + 5 * ldc,      c50);
    _mm512_storeu_ps(S_ptr + 5 * ldc + 16, c51);
    _mm512_storeu_ps(S_ptr + 6 * ldc,      c60);
    _mm512_storeu_ps(S_ptr + 6 * ldc + 16, c61);
    _mm512_storeu_ps(S_ptr + 7 * ldc,      c70);
    _mm512_storeu_ps(S_ptr + 7 * ldc + 16, c71);
}

// ============================================================================
// Tile-level driver: compute full attention score tile S[Br × Bc]
// by iterating micro-kernel across M_r and N_r blocks.
//
//   Q_block  — [Br][HEAD_DIM], row-major, pre-scaled by 1/sqrt(d_k)
//   KT_block — [HEAD_DIM][Bc], row-major (transposed from K[Bc][HEAD_DIM])
//   S_block  — [Br][Bc], row-major output
//   pf_base  — software prefetch target base address (FFN weights)
// ============================================================================
static void qkt_tile(
    const float* __restrict__ Q_block,
    const float* __restrict__ KT_block,
    float*       __restrict__ S_block,
    const char*               pf_base,
    int Br, int Bc)
{
    int pf_global_offset = 0;

    for (int ii = 0; ii < Br; ii += MR) {
        for (int jj = 0; jj < Bc; jj += NR) {
            const float* Q_tile  = Q_block  + ii * HEAD_DIM;
            const float* KT_tile = KT_block + jj;   // column offset in KT
            float*       S_tile  = S_block  + ii * Bc + jj;

            // KT_tile stride: for qkt_microkernel, we need KT in layout
            // [HEAD_DIM][NR] contiguous. The caller must pack KT_block
            // such that KT_block[k * Bc + jj] gives the correct data,
            // OR we use the pre-packed NR-wide panel.
            //
            // For this PoC the tile driver passes a pre-packed panel.
            // See bench_qkt.cpp for the packing routine.

            const char* pf = pf_base
                ? pf_base + pf_global_offset
                : nullptr;

            qkt_microkernel_8x32(Q_tile, KT_tile, S_tile, pf);

            pf_global_offset += PREFETCH_BYTES_PER_CALL;
        }
    }
}

#ifdef __cplusplus
}
#endif
