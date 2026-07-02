#pragma once
// ============================================================================
// AccESM — Fused Online-Softmax Attention Tile (v2: Zero-Overhead)
//
// Performance fixes:
//   1. ZERO dynamic allocation in the hot path
//   2. K^T packing done ONCE per head (not per Q-block)
//   3. Vectorized K packing with AVX-512 gather
//   4. Eliminated V_padded — iterate only over real Bc columns
//   5. Pre-allocated workspace passed from caller
// ============================================================================

#include "microkernel_qkt.h"
#include "exp512.h"
#include <cmath>
#include <cstring>
#include <algorithm>

struct SoftmaxState {
    float* m;
    float* l;
    float* O;
};

// ============================================================================
// Vectorized K packing: K[Bc_real, d_k] → KT[d_k, Bc_padded] panels
// ============================================================================
static inline void pack_K_to_KT_avx512(
    const float* __restrict__ K_src,
    float* __restrict__ KT_dst,
    int Bc_real, int Bc_padded)
{
    const int num_panels = Bc_padded / NR;
    __m512i stride_idx = _mm512_mullo_epi32(
        _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),
        _mm512_set1_epi32(HEAD_DIM));

    for (int p = 0; p < num_panels; p++) {
        int j_base = p * NR;
        float* panel = KT_dst + p * HEAD_DIM * NR;

        for (int k = 0; k < HEAD_DIM; k++) {
            const float* col_base = K_src + j_base * HEAD_DIM + k;

            int j_end0 = std::min(16, Bc_real - j_base);
            if (j_end0 >= 16) {
                _mm512_storeu_ps(panel + k * NR,
                    _mm512_i32gather_ps(stride_idx, col_base, 4));
            } else if (j_end0 > 0) {
                __mmask16 mask0 = (__mmask16)((1u << j_end0) - 1);
                _mm512_storeu_ps(panel + k * NR,
                    _mm512_mask_i32gather_ps(_mm512_setzero_ps(), mask0, stride_idx, col_base, 4));
            } else {
                _mm512_storeu_ps(panel + k * NR, _mm512_setzero_ps());
            }

            int j_off1 = j_base + 16;
            int j_end1 = std::min(16, std::max(0, Bc_real - j_off1));
            const float* col_base1 = col_base + 16 * HEAD_DIM;
            if (j_end1 >= 16) {
                _mm512_storeu_ps(panel + k * NR + 16,
                    _mm512_i32gather_ps(stride_idx, col_base1, 4));
            } else if (j_end1 > 0) {
                __mmask16 mask1 = (__mmask16)((1u << j_end1) - 1);
                _mm512_storeu_ps(panel + k * NR + 16,
                    _mm512_mask_i32gather_ps(_mm512_setzero_ps(), mask1, stride_idx, col_base1, 4));
            } else {
                _mm512_storeu_ps(panel + k * NR + 16, _mm512_setzero_ps());
            }
        }
    }
}

// ============================================================================
// Fused online softmax + S·V strip
// ============================================================================
__attribute__((noinline))
static void fused_softmax_sv_strip(
    float*       __restrict__ S_strip,
    const float* __restrict__ V_block,
    SoftmaxState& state,
    int row_offset,
    int Bc_padded,
    int Bc_real)
{
    float local_max[MR];
    for (int r = 0; r < MR; r++) {
        __m512 vmax = _mm512_set1_ps(-1e30f);
        const float* row = S_strip + r * Bc_padded;
        for (int c = 0; c < Bc_padded; c += 16)
            vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(row + c));
        local_max[r] = _mm512_reduce_max_ps(vmax);
    }

    float local_sum[MR];
    for (int r = 0; r < MR; r++) {
        int gr = row_offset + r;
        float m_old = state.m[gr];
        float m_new = std::max(m_old, local_max[r]);
        float alpha = expf(m_old - m_new);

        __m512 valpha = _mm512_set1_ps(alpha);
        for (int d = 0; d < HEAD_DIM; d += 16) {
            __m512 o_old = _mm512_loadu_ps(state.O + gr * HEAD_DIM + d);
            _mm512_storeu_ps(state.O + gr * HEAD_DIM + d, _mm512_mul_ps(o_old, valpha));
        }

        __m512 vmn = _mm512_set1_ps(m_new);
        __m512 vsum = _mm512_setzero_ps();
        float* row = S_strip + r * Bc_padded;
        for (int c = 0; c < Bc_padded; c += 16) {
            __m512 pv = accesm_exp512_ps(_mm512_sub_ps(_mm512_loadu_ps(row + c), vmn));
            _mm512_storeu_ps(row + c, pv);
            vsum = _mm512_add_ps(vsum, pv);
        }
        local_sum[r] = _mm512_reduce_add_ps(vsum);
        state.l[gr] = alpha * state.l[gr] + local_sum[r];
        state.m[gr] = m_new;
    }

    // P · V — iterate only over Bc_real
    constexpr int SV_MR = 4;
    for (int rr = 0; rr < MR; rr += SV_MR) {
        int gr = row_offset + rr;
        __m512 o00=_mm512_loadu_ps(state.O+(gr+0)*HEAD_DIM+0),  o01=_mm512_loadu_ps(state.O+(gr+0)*HEAD_DIM+16),
               o02=_mm512_loadu_ps(state.O+(gr+0)*HEAD_DIM+32), o03=_mm512_loadu_ps(state.O+(gr+0)*HEAD_DIM+48);
        __m512 o10=_mm512_loadu_ps(state.O+(gr+1)*HEAD_DIM+0),  o11=_mm512_loadu_ps(state.O+(gr+1)*HEAD_DIM+16),
               o12=_mm512_loadu_ps(state.O+(gr+1)*HEAD_DIM+32), o13=_mm512_loadu_ps(state.O+(gr+1)*HEAD_DIM+48);
        __m512 o20=_mm512_loadu_ps(state.O+(gr+2)*HEAD_DIM+0),  o21=_mm512_loadu_ps(state.O+(gr+2)*HEAD_DIM+16),
               o22=_mm512_loadu_ps(state.O+(gr+2)*HEAD_DIM+32), o23=_mm512_loadu_ps(state.O+(gr+2)*HEAD_DIM+48);
        __m512 o30=_mm512_loadu_ps(state.O+(gr+3)*HEAD_DIM+0),  o31=_mm512_loadu_ps(state.O+(gr+3)*HEAD_DIM+16),
               o32=_mm512_loadu_ps(state.O+(gr+3)*HEAD_DIM+32), o33=_mm512_loadu_ps(state.O+(gr+3)*HEAD_DIM+48);

        for (int bc = 0; bc < Bc_real; bc++) {
            __m512 v0=_mm512_loadu_ps(V_block+bc*HEAD_DIM+0),  v1=_mm512_loadu_ps(V_block+bc*HEAD_DIM+16),
                   v2=_mm512_loadu_ps(V_block+bc*HEAD_DIM+32), v3=_mm512_loadu_ps(V_block+bc*HEAD_DIM+48);
            __m512 pb;
            pb=_mm512_set1_ps(S_strip[(rr+0)*Bc_padded+bc]);
            o00=_mm512_fmadd_ps(pb,v0,o00); o01=_mm512_fmadd_ps(pb,v1,o01); o02=_mm512_fmadd_ps(pb,v2,o02); o03=_mm512_fmadd_ps(pb,v3,o03);
            pb=_mm512_set1_ps(S_strip[(rr+1)*Bc_padded+bc]);
            o10=_mm512_fmadd_ps(pb,v0,o10); o11=_mm512_fmadd_ps(pb,v1,o11); o12=_mm512_fmadd_ps(pb,v2,o12); o13=_mm512_fmadd_ps(pb,v3,o13);
            pb=_mm512_set1_ps(S_strip[(rr+2)*Bc_padded+bc]);
            o20=_mm512_fmadd_ps(pb,v0,o20); o21=_mm512_fmadd_ps(pb,v1,o21); o22=_mm512_fmadd_ps(pb,v2,o22); o23=_mm512_fmadd_ps(pb,v3,o23);
            pb=_mm512_set1_ps(S_strip[(rr+3)*Bc_padded+bc]);
            o30=_mm512_fmadd_ps(pb,v0,o30); o31=_mm512_fmadd_ps(pb,v1,o31); o32=_mm512_fmadd_ps(pb,v2,o32); o33=_mm512_fmadd_ps(pb,v3,o33);
        }
        _mm512_storeu_ps(state.O+(gr+0)*HEAD_DIM+0,o00);  _mm512_storeu_ps(state.O+(gr+0)*HEAD_DIM+16,o01);
        _mm512_storeu_ps(state.O+(gr+0)*HEAD_DIM+32,o02); _mm512_storeu_ps(state.O+(gr+0)*HEAD_DIM+48,o03);
        _mm512_storeu_ps(state.O+(gr+1)*HEAD_DIM+0,o10);  _mm512_storeu_ps(state.O+(gr+1)*HEAD_DIM+16,o11);
        _mm512_storeu_ps(state.O+(gr+1)*HEAD_DIM+32,o12); _mm512_storeu_ps(state.O+(gr+1)*HEAD_DIM+48,o13);
        _mm512_storeu_ps(state.O+(gr+2)*HEAD_DIM+0,o20);  _mm512_storeu_ps(state.O+(gr+2)*HEAD_DIM+16,o21);
        _mm512_storeu_ps(state.O+(gr+2)*HEAD_DIM+32,o22); _mm512_storeu_ps(state.O+(gr+2)*HEAD_DIM+48,o23);
        _mm512_storeu_ps(state.O+(gr+3)*HEAD_DIM+0,o30);  _mm512_storeu_ps(state.O+(gr+3)*HEAD_DIM+16,o31);
        _mm512_storeu_ps(state.O+(gr+3)*HEAD_DIM+32,o32); _mm512_storeu_ps(state.O+(gr+3)*HEAD_DIM+48,o33);
    }
}

// ============================================================================
// Scaled K packing — identical to pack_K_to_KT_avx512 but multiplies by `scale`
// during the copy, folding the 1/√d_k factor into the K panels so the micro-
// kernel output Q·(scale·K)^T already has softmax pre-scaling applied.
// ============================================================================
static inline void pack_K_to_KT_scaled_avx512(
    const float* __restrict__ K_src,
    float* __restrict__ KT_dst,
    int Bc_real, int Bc_padded,
    float scale)
{
    const int num_panels = Bc_padded / NR;
    __m512i stride_idx = _mm512_mullo_epi32(
        _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),
        _mm512_set1_epi32(HEAD_DIM));
    __m512 vs = _mm512_set1_ps(scale);

    for (int p = 0; p < num_panels; p++) {
        int j_base = p * NR;
        float* panel = KT_dst + p * HEAD_DIM * NR;

        for (int k = 0; k < HEAD_DIM; k++) {
            const float* col_base = K_src + j_base * HEAD_DIM + k;

            int j_end0 = std::min(16, Bc_real - j_base);
            if (j_end0 >= 16) {
                __m512 v = _mm512_i32gather_ps(stride_idx, col_base, 4);
                _mm512_storeu_ps(panel + k * NR, _mm512_mul_ps(vs, v));
            } else if (j_end0 > 0) {
                __mmask16 mask0 = (__mmask16)((1u << j_end0) - 1);
                __m512 v = _mm512_mask_i32gather_ps(
                    _mm512_setzero_ps(), mask0, stride_idx, col_base, 4);
                _mm512_storeu_ps(panel + k * NR, _mm512_mul_ps(vs, v));
            } else {
                _mm512_storeu_ps(panel + k * NR, _mm512_setzero_ps());
            }

            int j_off1 = j_base + 16;
            int j_end1 = std::min(16, std::max(0, Bc_real - j_off1));
            const float* col_base1 = col_base + 16 * HEAD_DIM;
            if (j_end1 >= 16) {
                __m512 v = _mm512_i32gather_ps(stride_idx, col_base1, 4);
                _mm512_storeu_ps(panel + k * NR + 16, _mm512_mul_ps(vs, v));
            } else if (j_end1 > 0) {
                __mmask16 mask1 = (__mmask16)((1u << j_end1) - 1);
                __m512 v = _mm512_mask_i32gather_ps(
                    _mm512_setzero_ps(), mask1, stride_idx, col_base1, 4);
                _mm512_storeu_ps(panel + k * NR + 16, _mm512_mul_ps(vs, v));
            } else {
                _mm512_storeu_ps(panel + k * NR + 16, _mm512_setzero_ps());
            }
        }
    }
}

// ============================================================================
// Workspace layout per head
// ============================================================================
static constexpr int TILE_BR = 256;
static constexpr int TILE_BC = 256;
static constexpr int MAX_KV_BLOCKS = 8;
static constexpr int WS_SIZE_PER_HEAD =
    TILE_BR * TILE_BC +
    MAX_KV_BLOCKS * HEAD_DIM * TILE_BC +
    2 * TILE_BR;

// Workspace size required for a given KV length.
// Layout: S_tile[TILE_BR*TILE_BC] | KT_all[blocks*HEAD_DIM*TILE_BC]
//       | m_buf[TILE_BR] | l_buf[TILE_BR] | O_scratch[TILE_BR*HEAD_DIM]
// The O_scratch block is only written when the strided-output path is used;
// reserving it unconditionally keeps callers simple and costs ~1KB.
static inline int64_t ws_size_for_kv(int kv_len) {
    int blocks = (kv_len + TILE_BC - 1) / TILE_BC;
    if (blocks < 1) blocks = 1;
    return (int64_t)TILE_BR * TILE_BC
         + (int64_t)blocks * HEAD_DIM * TILE_BC
         + (int64_t)2 * TILE_BR
         + (int64_t)TILE_BR * HEAD_DIM;
}

// ============================================================================
// cpu_flash_attention_head v2 — Zero-Overhead
// ============================================================================
static void cpu_flash_attention_head(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float*       __restrict__ O,
    float*       __restrict__ workspace,
    int Q_rows,
    int KV_len)
{
    const int num_k_blocks = (KV_len + TILE_BC - 1) / TILE_BC;

    float* S_tile = workspace;
    float* KT_all = workspace + TILE_BR * TILE_BC;
    float* m_buf  = KT_all + num_k_blocks * HEAD_DIM * TILE_BC;
    float* l_buf  = m_buf + TILE_BR;

    // Pack ALL K-blocks ONCE
    for (int kb = 0; kb < num_k_blocks; kb++) {
        int kj = kb * TILE_BC;
        int cur_Bc_real = std::min(TILE_BC, KV_len - kj);
        int cur_Bc_padded = ((cur_Bc_real + NR - 1) / NR) * NR;
        pack_K_to_KT_avx512(K + kj * HEAD_DIM, KT_all + kb * HEAD_DIM * TILE_BC,
                             cur_Bc_real, cur_Bc_padded);
    }

    for (int qi = 0; qi < Q_rows; qi += TILE_BR) {
        int cur_Br = std::min(TILE_BR, Q_rows - qi);

        SoftmaxState state;
        state.m = m_buf; state.l = l_buf;
        state.O = O + qi * HEAD_DIM;
        for (int r = 0; r < cur_Br; r++) { m_buf[r] = -1e30f; l_buf[r] = 0.0f; }
        memset(state.O, 0, cur_Br * HEAD_DIM * sizeof(float));

        for (int kb = 0; kb < num_k_blocks; kb++) {
            int kj = kb * TILE_BC;
            int cur_Bc_real = std::min(TILE_BC, KV_len - kj);
            int cur_Bc_padded = ((cur_Bc_real + NR - 1) / NR) * NR;

            const float* KT_panel = KT_all + kb * HEAD_DIM * TILE_BC;
            const float* Q_block = Q + qi * HEAD_DIM;
            int num_panels = cur_Bc_padded / NR;

            for (int ii = 0; ii < cur_Br; ii += MR) {
                for (int p = 0; p < num_panels; p++) {
                    qkt_microkernel_8x32(
                        Q_block + ii * HEAD_DIM,
                        KT_panel + p * HEAD_DIM * NR,
                        S_tile + ii * cur_Bc_padded + p * NR,
                        nullptr, cur_Bc_padded);
                }
            }

            if (cur_Bc_real < cur_Bc_padded) {
                for (int ii = 0; ii < cur_Br; ii++)
                    for (int c = cur_Bc_real; c < cur_Bc_padded; c++)
                        S_tile[ii * cur_Bc_padded + c] = -1e30f;
            }

            const float* V_block = V + kj * HEAD_DIM;
            for (int ii = 0; ii < cur_Br; ii += MR) {
                fused_softmax_sv_strip(S_tile + ii * cur_Bc_padded, V_block,
                                       state, ii, cur_Bc_padded, cur_Bc_real);
            }
        }

        for (int r = 0; r < cur_Br; r++) {
            float inv_l = 1.0f / state.l[r];
            __m512 vinv = _mm512_set1_ps(inv_l);
            for (int d = 0; d < HEAD_DIM; d += 16) {
                __m512 ov = _mm512_loadu_ps(state.O + r * HEAD_DIM + d);
                _mm512_storeu_ps(state.O + r * HEAD_DIM + d, _mm512_mul_ps(ov, vinv));
            }
        }
    }
}

// ============================================================================
// cpu_flash_attention_head_scaled — aligned Q_rows (must be multiple of MR)
//
// Identical to cpu_flash_attention_head but folds the softmax `scale` factor
// (typically 1/√d_k) into K during packing. This eliminates the need for the
// caller to pre-scale Q.
//
// Requires: Q_rows % MR == 0. Callers should dispatch rows [Q_rows, T_q)
// through cpu_attention_segment_tail_rows for the remainder.
// ============================================================================
// O_row_stride: elements between successive output rows. Pass HEAD_DIM for
// the classic [H, T, D] contiguous-per-head layout, or H*D to write directly
// into a [T, H, D] (== [T, 1, E]) shared buffer (head h at offset h*HEAD_DIM).
// The softmax state uses an internal scratch row buffer so it doesn't depend
// on the output stride.
static void cpu_flash_attention_head_scaled(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float*       __restrict__ O,
    float*       __restrict__ workspace,
    int Q_rows,
    int KV_len,
    float scale,
    int O_row_stride = HEAD_DIM)
{
    const int num_k_blocks = (KV_len + TILE_BC - 1) / TILE_BC;

    float* S_tile = workspace;
    float* KT_all = workspace + TILE_BR * TILE_BC;
    float* m_buf  = KT_all + num_k_blocks * HEAD_DIM * TILE_BC;
    float* l_buf  = m_buf + TILE_BR;
    // Scratch block for accumulating O contiguously in strips of TILE_BR rows;
    // we only flush to the (possibly strided) output after the softmax rescale.
    float* O_scratch = l_buf + TILE_BR;

    for (int kb = 0; kb < num_k_blocks; kb++) {
        int kj = kb * TILE_BC;
        int cur_Bc_real = std::min(TILE_BC, KV_len - kj);
        int cur_Bc_padded = ((cur_Bc_real + NR - 1) / NR) * NR;
        pack_K_to_KT_scaled_avx512(
            K + kj * HEAD_DIM,
            KT_all + kb * HEAD_DIM * TILE_BC,
            cur_Bc_real, cur_Bc_padded, scale);
    }

    const bool strided_O = (O_row_stride != HEAD_DIM);

    for (int qi = 0; qi < Q_rows; qi += TILE_BR) {
        int cur_Br = std::min(TILE_BR, Q_rows - qi);

        SoftmaxState state;
        state.m = m_buf; state.l = l_buf;
        // When O is stride-HEAD_DIM we write the accumulator straight into
        // the caller's buffer (the prior behaviour). Otherwise accumulate
        // into O_scratch so the inner loops keep their contiguous layout,
        // and copy out with the real stride after the final rescale.
        state.O = strided_O ? O_scratch : (O + qi * HEAD_DIM);
        for (int r = 0; r < cur_Br; r++) { m_buf[r] = -1e30f; l_buf[r] = 0.0f; }
        memset(state.O, 0, cur_Br * HEAD_DIM * sizeof(float));

        for (int kb = 0; kb < num_k_blocks; kb++) {
            int kj = kb * TILE_BC;
            int cur_Bc_real = std::min(TILE_BC, KV_len - kj);
            int cur_Bc_padded = ((cur_Bc_real + NR - 1) / NR) * NR;

            const float* KT_panel = KT_all + kb * HEAD_DIM * TILE_BC;
            const float* Q_block = Q + qi * HEAD_DIM;
            int num_panels = cur_Bc_padded / NR;

            for (int ii = 0; ii < cur_Br; ii += MR) {
                for (int p = 0; p < num_panels; p++) {
                    qkt_microkernel_8x32(
                        Q_block + ii * HEAD_DIM,
                        KT_panel + p * HEAD_DIM * NR,
                        S_tile + ii * cur_Bc_padded + p * NR,
                        nullptr, cur_Bc_padded);
                }
            }

            if (cur_Bc_real < cur_Bc_padded) {
                for (int ii = 0; ii < cur_Br; ii++)
                    for (int c = cur_Bc_real; c < cur_Bc_padded; c++)
                        S_tile[ii * cur_Bc_padded + c] = -1e30f;
            }

            const float* V_block = V + kj * HEAD_DIM;
            for (int ii = 0; ii < cur_Br; ii += MR) {
                fused_softmax_sv_strip(S_tile + ii * cur_Bc_padded, V_block,
                                       state, ii, cur_Bc_padded, cur_Bc_real);
            }
        }

        if (strided_O) {
            // Rescale + scatter to strided output.
            for (int r = 0; r < cur_Br; r++) {
                float inv_l = 1.0f / state.l[r];
                __m512 vinv = _mm512_set1_ps(inv_l);
                float* o_dst = O + (int64_t)(qi + r) * O_row_stride;
                for (int d = 0; d < HEAD_DIM; d += 16) {
                    __m512 ov = _mm512_loadu_ps(state.O + r * HEAD_DIM + d);
                    _mm512_storeu_ps(o_dst + d, _mm512_mul_ps(ov, vinv));
                }
            }
        } else {
            for (int r = 0; r < cur_Br; r++) {
                float inv_l = 1.0f / state.l[r];
                __m512 vinv = _mm512_set1_ps(inv_l);
                for (int d = 0; d < HEAD_DIM; d += 16) {
                    __m512 ov = _mm512_loadu_ps(state.O + r * HEAD_DIM + d);
                    _mm512_storeu_ps(state.O + r * HEAD_DIM + d, _mm512_mul_ps(ov, vinv));
                }
            }
        }
    }
}

// ============================================================================
// cpu_attention_segment_tail_rows — processes Q rows [row_start, row_end)
// via direct (vectorized) attention: S = scale · Q · K^T, P = softmax(S),
// O = P · V. Used for the rows that are NOT a multiple of MR in the fused
// flash-attention path.
//
// scratch_scores: caller-provided buffer of length >= KV_len (float, 64B-aligned
// is preferred). We read/write exactly KV_len entries.
// ============================================================================
static void cpu_attention_segment_tail_rows(
    const float* __restrict__ Q,   // [T, HEAD_DIM] row-major
    const float* __restrict__ K,   // [KV_len, HEAD_DIM] row-major
    const float* __restrict__ V,   // [KV_len, HEAD_DIM] row-major
    float*       __restrict__ O,   // output, row_stride configurable
    float*       __restrict__ scratch_scores,
    int row_start, int row_end,
    int KV_len,
    float scale,
    int O_row_stride = HEAD_DIM)
{
    for (int r = row_start; r < row_end; r++) {
        const float* q_row = Q + r * HEAD_DIM;
        __m512 vs = _mm512_set1_ps(scale);
        __m512 q0 = _mm512_mul_ps(_mm512_loadu_ps(q_row + 0),  vs);
        __m512 q1 = _mm512_mul_ps(_mm512_loadu_ps(q_row + 16), vs);
        __m512 q2 = _mm512_mul_ps(_mm512_loadu_ps(q_row + 32), vs);
        __m512 q3 = _mm512_mul_ps(_mm512_loadu_ps(q_row + 48), vs);

        float m_max = -1e30f;
        for (int j = 0; j < KV_len; j++) {
            const float* k_row = K + j * HEAD_DIM;
            __m512 acc = _mm512_mul_ps(q0, _mm512_loadu_ps(k_row + 0));
            acc = _mm512_fmadd_ps(q1, _mm512_loadu_ps(k_row + 16), acc);
            acc = _mm512_fmadd_ps(q2, _mm512_loadu_ps(k_row + 32), acc);
            acc = _mm512_fmadd_ps(q3, _mm512_loadu_ps(k_row + 48), acc);
            float sv = _mm512_reduce_add_ps(acc);
            scratch_scores[j] = sv;
            if (sv > m_max) m_max = sv;
        }

        float sum = 0.0f;
        for (int j = 0; j < KV_len; j++) {
            float e = expf(scratch_scores[j] - m_max);
            scratch_scores[j] = e;
            sum += e;
        }
        float inv_sum = 1.0f / sum;

        __m512 o0 = _mm512_setzero_ps();
        __m512 o1 = _mm512_setzero_ps();
        __m512 o2 = _mm512_setzero_ps();
        __m512 o3 = _mm512_setzero_ps();
        for (int j = 0; j < KV_len; j++) {
            __m512 pv = _mm512_set1_ps(scratch_scores[j]);
            const float* v_row = V + j * HEAD_DIM;
            o0 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(v_row + 0),  o0);
            o1 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(v_row + 16), o1);
            o2 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(v_row + 32), o2);
            o3 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(v_row + 48), o3);
        }
        __m512 vinv = _mm512_set1_ps(inv_sum);
        float* o_dst = O + (int64_t)r * O_row_stride;
        _mm512_storeu_ps(o_dst + 0,  _mm512_mul_ps(o0, vinv));
        _mm512_storeu_ps(o_dst + 16, _mm512_mul_ps(o1, vinv));
        _mm512_storeu_ps(o_dst + 32, _mm512_mul_ps(o2, vinv));
        _mm512_storeu_ps(o_dst + 48, _mm512_mul_ps(o3, vinv));
    }
}
