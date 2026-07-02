// ============================================================================
// AccESM — PyTorch C++ Extension: ATen Operator Binding
//
// Wraps our AVX-512 micro-kernels as a custom PyTorch operator that can be
// called from Python via torch.ops.accesm.fused_attention.
//
// Task 1: Memory safety (contiguity, alignment, dtype checks)
// Task 2: OpenMP/PyTorch threading bridge with NUMA pinning
// ============================================================================

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <omp.h>

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sched.h>

#include <algorithm>
#include <vector>

#include "microkernel_qkt.h"
#include "attention_fused.h"
#include "numa_utils.h"
#include "rope_fused.h"
#include "qkv_split_rope.h"
#include "qkv_split_rope.h"

// ============================================================================
// Task 1: ATen C++ Wrapper — fused_attention_forward
//
// Input tensors (from ESM's MultiheadAttention, AFTER projections + RoPE):
//   Q: [B*H, T, d_k]  — pre-scaled by 1/√d_k
//   K: [B*H, T, d_k]
//   V: [B*H, T, d_k]
//   key_padding_mask: [B, T] or empty — bool mask for padding tokens
//
// Output:
//   O: [B*H, T, d_k]  — attention output (before out_proj)
//
// MEMORY SAFETY:
//   1. .is_contiguous() check: our raw pointer kernels require contiguous
//      memory. If a tensor is not contiguous (e.g., from .transpose()),
//      we call .contiguous() which allocates a new buffer.
//   2. Alignment: PyTorch's default allocator (CachingAllocator) uses
//      256-byte alignment on CPU. This EXCEEDS our 64-byte requirement.
//      We use _mm512_loadu_ps (unaligned load) as a safety net, which has
//      ZERO performance penalty on Ice Lake when data is actually aligned
//      (the hardware detects alignment at runtime).
//   3. dtype: enforce float32 (our kernels are FP32-only).
// ============================================================================

torch::Tensor fused_attention_forward(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    c10::optional<torch::Tensor> key_padding_mask,
    int64_t num_heads)
{
    // ---- Input Validation ----
    TORCH_CHECK(Q.device().is_cpu(), "AccESM: Q must be a CPU tensor");
    TORCH_CHECK(K.device().is_cpu(), "AccESM: K must be a CPU tensor");
    TORCH_CHECK(V.device().is_cpu(), "AccESM: V must be a CPU tensor");

    TORCH_CHECK(Q.scalar_type() == at::kFloat,
                "AccESM: Q must be float32, got ", Q.scalar_type());
    TORCH_CHECK(K.scalar_type() == at::kFloat,
                "AccESM: K must be float32, got ", K.scalar_type());
    TORCH_CHECK(V.scalar_type() == at::kFloat,
                "AccESM: V must be float32, got ", V.scalar_type());

    TORCH_CHECK(Q.dim() == 3 && K.dim() == 3 && V.dim() == 3,
                "AccESM: Q, K, V must be 3D [B*H, T, d_k]");

    const int64_t BH = Q.size(0);       // batch_size * num_heads
    const int64_t T  = Q.size(1);       // sequence length
    const int64_t dk = Q.size(2);       // head dimension

    TORCH_CHECK(dk == HEAD_DIM,
                "AccESM: head_dim must be ", HEAD_DIM, ", got ", dk);
    TORCH_CHECK(K.size(0) == BH && K.size(1) == T && K.size(2) == dk,
                "AccESM: K shape mismatch");
    TORCH_CHECK(V.size(0) == BH && V.size(1) == T && V.size(2) == dk,
                "AccESM: V shape mismatch");

    // ---- Contiguity Enforcement ----
    Q = Q.contiguous();
    K = K.contiguous();
    V = V.contiguous();

    // ---- Sequence length alignment ----
    // Micro-kernel processes MR=8 rows at a time. Round T DOWN to nearest
    // multiple of MR. Tail rows handled by PyTorch native after main loop.
    const int64_t T_aligned = (T / MR) * MR;

    // ---- Extract raw pointers ----
    const float* Q_data = Q.data_ptr<float>();
    const float* K_data = K.data_ptr<float>();
    const float* V_data = V.data_ptr<float>();

    // ---- Allocate output ----
    torch::Tensor O = torch::zeros_like(Q);
    float* O_data = O.data_ptr<float>();

    // ---- Persistent workspace (static, allocated once, reused across calls) ----
    // Thread-local static workspace eliminates ALL malloc/free in the hot path.
    // Each OMP thread gets its own WS_SIZE_PER_HEAD-float buffer.
    static thread_local std::vector<float> tls_workspace;
    const int64_t ws_per_head = WS_SIZE_PER_HEAD;

    // ================================================================
    // Task 2: OpenMP / PyTorch Threading Bridge
    //
    // PROBLEM: PyTorch uses its own internal thread pool (at::parallel_for)
    // which does NOT respect our NUMA pinning. If we use at::parallel_for,
    // threads may migrate across sockets.
    //
    // SOLUTION: Use raw OpenMP with explicit thread pinning.
    //
    // Strategy:
    //   1. Detect which NUMA node we're running on (from the main thread's
    //      CPU affinity, set externally via numactl --cpunodebind).
    //   2. Temporarily set OMP_NUM_THREADS to match our socket's core count.
    //   3. Inside #pragma omp parallel, pin each thread to a specific
    //      physical core on the local NUMA node.
    //   4. Distribute attention heads across threads (1 head per core).
    //
    // THREAD OVERSUBSCRIPTION PREVENTION:
    //   PyTorch sets its own intra-op thread count (torch.get_num_threads()).
    //   We save it, set it to 1 for the duration of our kernel (since we
    //   manage threading ourselves via OpenMP), then restore it afterward.
    //   This prevents PyTorch's thread pool from competing with our OMP
    //   threads for the same cores.
    // ================================================================

    // Thread configuration — cached across calls to avoid repeated syscalls
    static int cached_socket = -1;
    static int cached_base_core = -1;
    if (cached_socket < 0) {
        int cpu = sched_getcpu();
        cached_socket = (cpu >= 20) ? 1 : 0;
        cached_base_core = cached_socket * 20;
    }

    const int omp_threads = std::min((int)BH, 20);

    // Temporarily disable PyTorch's thread pool
    const int saved_threads = at::get_num_threads();
    at::set_num_threads(1);

    #pragma omp parallel num_threads(omp_threads)
    {
        int tid = omp_get_thread_num();

        // Pin once: after first call, sched_setaffinity is a no-op (already pinned)
        static thread_local bool pinned = false;
        if (!pinned) {
            pin_thread_to_core(cached_base_core + tid);
            pinned = true;
        }

        // Thread-local workspace: allocated once, reused forever
        static thread_local std::vector<float> my_ws;
        if ((int64_t)my_ws.size() < ws_per_head)
            my_ws.resize(ws_per_head);
        float* my_workspace = my_ws.data();

        for (int64_t h = tid; h < BH; h += omp_threads) {
            const float* Q_head = Q_data + h * T * dk;
            const float* K_head = K_data + h * T * dk;
            const float* V_head = V_data + h * T * dk;
            float*       O_head = O_data + h * T * dk;

            if (T_aligned > 0) {
                cpu_flash_attention_head(
                    Q_head, K_head, V_head, O_head,
                    my_workspace, (int)T_aligned, (int)T);
            }
        }
    }

    at::set_num_threads(saved_threads);

    // ---- Handle tail rows (T_tail = T - T_aligned) via PyTorch native ----
    if (T_aligned < T) {
        auto Q_tail = Q.slice(1, T_aligned, T);  // [BH, T_tail, dk]
        auto K_full = K;                          // [BH, T, dk] — attend to ALL keys
        auto S_tail = torch::bmm(Q_tail, K_full.transpose(1, 2));  // [BH, T_tail, T]
        auto P_tail = torch::softmax(S_tail, /*dim=*/-1);
        auto O_tail = torch::bmm(P_tail, V);     // [BH, T_tail, dk]
        // Copy tail rows into output
        O.slice(1, T_aligned, T).copy_(O_tail);
    }

    return O;
}

// ============================================================================
// fused_segmented_attention — single-dispatch variable-length attention
//
// Input:
//   Q, K, V        : [B*H, T, 64] fp32 contig (NOT pre-scaled)
//   segment_offsets: int64 [S+1] cumulative token offsets in [0, T]
//   num_heads      : (unused; kept for API symmetry with fused_attention)
//   scale          : softmax scale factor (default 1/√d_k = 0.125 for d_k=64)
//
// Output:
//   O              : [B*H, T, 64] fp32 — row r within segment s attends only
//                    to keys/values within the same segment s. Rows outside
//                    any segment (e.g. padding) are left zero.
//
// Parallelization:
//   Work items = (head, segment) pairs (B*H * S total). A single OMP parallel
//   region sweeps all work items with dynamic scheduling, reusing thread-local
//   workspace and calling cpu_flash_attention_head_scaled per work item.
//   Tail rows (T_seg % MR != 0) go through cpu_attention_segment_tail_rows
//   inside the same OMP thread — no additional dispatch.
// ============================================================================
torch::Tensor fused_segmented_attention(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor segment_offsets,
    int64_t num_heads,
    double scale)
{
    (void)num_heads;  // BH = Q.size(0) already encodes heads; arg kept for API symmetry

    TORCH_CHECK(Q.device().is_cpu(), "AccESM: Q must be CPU");
    TORCH_CHECK(K.device().is_cpu(), "AccESM: K must be CPU");
    TORCH_CHECK(V.device().is_cpu(), "AccESM: V must be CPU");
    TORCH_CHECK(Q.scalar_type() == at::kFloat, "AccESM: Q must be float32");
    TORCH_CHECK(K.scalar_type() == at::kFloat, "AccESM: K must be float32");
    TORCH_CHECK(V.scalar_type() == at::kFloat, "AccESM: V must be float32");
    TORCH_CHECK(Q.dim() == 3 && K.dim() == 3 && V.dim() == 3,
                "AccESM: Q/K/V must be 3D [B*H, T, d_k]");

    const int64_t BH = Q.size(0);
    const int64_t T  = Q.size(1);
    const int64_t dk = Q.size(2);
    TORCH_CHECK(dk == HEAD_DIM, "AccESM: head_dim must be ", HEAD_DIM, ", got ", dk);
    TORCH_CHECK(K.size(0) == BH && K.size(1) == T && K.size(2) == dk,
                "AccESM: K shape mismatch");
    TORCH_CHECK(V.size(0) == BH && V.size(1) == T && V.size(2) == dk,
                "AccESM: V shape mismatch");

    TORCH_CHECK(segment_offsets.device().is_cpu(),
                "AccESM: segment_offsets must be a CPU tensor");
    TORCH_CHECK(segment_offsets.scalar_type() == at::kLong,
                "AccESM: segment_offsets must be int64");
    TORCH_CHECK(segment_offsets.dim() == 1 && segment_offsets.size(0) >= 2,
                "AccESM: segment_offsets must be 1D with >= 2 entries");

    Q = Q.contiguous();
    K = K.contiguous();
    V = V.contiguous();
    segment_offsets = segment_offsets.contiguous();

    const int64_t S = segment_offsets.size(0) - 1;
    const int64_t* offsets = segment_offsets.data_ptr<int64_t>();
    TORCH_CHECK(offsets[0] >= 0 && offsets[S] <= T,
                "AccESM: segment offsets out of bounds [0, T]");
    for (int64_t s = 0; s < S; s++) {
        TORCH_CHECK(offsets[s + 1] >= offsets[s],
                    "AccESM: segment_offsets must be non-decreasing");
    }

    const float* Q_data = Q.data_ptr<float>();
    const float* K_data = K.data_ptr<float>();
    const float* V_data = V.data_ptr<float>();

    torch::Tensor O = torch::zeros_like(Q);
    float* O_data = O.data_ptr<float>();

    // Flatten (head, segment) work items; drop empty segments.
    struct SegWork {
        int32_t head;
        int32_t start;
        int32_t len;
    };
    std::vector<SegWork> works;
    works.reserve((size_t)BH * (size_t)S);
    int max_seg_len = 0;
    for (int64_t h = 0; h < BH; h++) {
        for (int64_t s = 0; s < S; s++) {
            int64_t st = offsets[s];
            int64_t en = offsets[s + 1];
            int64_t len = en - st;
            if (len <= 0) continue;
            works.push_back({(int32_t)h, (int32_t)st, (int32_t)len});
            if ((int)len > max_seg_len) max_seg_len = (int)len;
        }
    }
    const int num_works = (int)works.size();
    if (num_works == 0) return O;

    // Static LPT: process longest segments first for better balance under
    // dynamic scheduling (prevents a single long tail from serializing).
    std::sort(works.begin(), works.end(),
        [](const SegWork& a, const SegWork& b) { return a.len > b.len; });

    // NUMA pinning — reuse the same logic as fused_attention_forward.
    static int cached_socket = -1;
    static int cached_base_core = -1;
    if (cached_socket < 0) {
        int cpu = sched_getcpu();
        cached_socket = (cpu >= 20) ? 1 : 0;
        cached_base_core = cached_socket * 20;
    }

    const int omp_threads = std::min(num_works, 20);
    const int saved_threads = at::get_num_threads();
    at::set_num_threads(1);

    const float scale_f = (float)scale;
    const int64_t ws_needed = ws_size_for_kv(max_seg_len);
    const int64_t scratch_needed = std::max<int64_t>(max_seg_len, 1);

    #pragma omp parallel num_threads(omp_threads)
    {
        int tid = omp_get_thread_num();

        static thread_local bool pinned = false;
        if (!pinned) {
            pin_thread_to_core(cached_base_core + tid);
            pinned = true;
        }

        static thread_local std::vector<float> tls_ws;
        static thread_local std::vector<float> tls_scratch;
        if ((int64_t)tls_ws.size() < ws_needed) tls_ws.resize(ws_needed);
        if ((int64_t)tls_scratch.size() < scratch_needed) tls_scratch.resize(scratch_needed);
        float* workspace = tls_ws.data();
        float* scratch   = tls_scratch.data();

        #pragma omp for schedule(dynamic, 1) nowait
        for (int i = 0; i < num_works; i++) {
            const SegWork w = works[i];
            const int64_t base = ((int64_t)w.head * T + (int64_t)w.start) * HEAD_DIM;
            const float* Q_seg = Q_data + base;
            const float* K_seg = K_data + base;
            const float* V_seg = V_data + base;
            float*       O_seg = O_data + base;

            const int T_seg     = (int)w.len;
            const int T_aligned = (T_seg / MR) * MR;

            if (T_aligned > 0) {
                cpu_flash_attention_head_scaled(
                    Q_seg, K_seg, V_seg, O_seg,
                    workspace, T_aligned, T_seg, scale_f);
            }
            if (T_aligned < T_seg) {
                cpu_attention_segment_tail_rows(
                    Q_seg, K_seg, V_seg, O_seg,
                    scratch, T_aligned, T_seg, T_seg, scale_f);
            }
        }
    }

    at::set_num_threads(saved_threads);
    return O;
}

// ============================================================================
// Operator Registration — makes it callable as torch.ops.accesm.*
// ============================================================================

// ============================================================================
// fused_segmented_attention_thd — same math as fused_segmented_attention but
// writes the output directly in [T_total, H, D] layout (equivalent to
// [T_total, 1, H*D]). This lets the caller skip the attn-output transpose
// ("O.permute(2,0,1,3).reshape(T, B, E)") that previously shows up as
// aten::copy_ in profiles.
//
// Q, K, V: [BH, T, d_k]  float32 contiguous (same as fused_segmented_attention)
// Output:  [T_total, num_heads, HEAD_DIM] float32 contiguous
// ============================================================================
torch::Tensor fused_segmented_attention_thd(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor segment_offsets,
    int64_t num_heads,
    double scale)
{
    TORCH_CHECK(Q.device().is_cpu() && K.device().is_cpu() && V.device().is_cpu(),
                "AccESM: Q/K/V must be CPU");
    TORCH_CHECK(Q.scalar_type() == at::kFloat &&
                K.scalar_type() == at::kFloat &&
                V.scalar_type() == at::kFloat,
                "AccESM: Q/K/V must be float32");
    TORCH_CHECK(Q.dim() == 3 && K.dim() == 3 && V.dim() == 3,
                "AccESM: Q/K/V must be 3D [B*H, T, d_k]");

    const int64_t BH = Q.size(0);
    const int64_t T  = Q.size(1);
    const int64_t dk = Q.size(2);
    TORCH_CHECK(dk == HEAD_DIM, "AccESM: head_dim must be ", HEAD_DIM);
    TORCH_CHECK(BH == num_heads,
                "fused_segmented_attention_thd assumes bsz==1: BH (", BH,
                ") must equal num_heads (", num_heads, ")");

    TORCH_CHECK(segment_offsets.device().is_cpu(),
                "segment_offsets must be CPU");
    TORCH_CHECK(segment_offsets.scalar_type() == at::kLong,
                "segment_offsets must be int64");
    TORCH_CHECK(segment_offsets.dim() == 1 && segment_offsets.size(0) >= 2,
                "segment_offsets must be 1D with >= 2 entries");

    Q = Q.contiguous();
    K = K.contiguous();
    V = V.contiguous();
    segment_offsets = segment_offsets.contiguous();

    const int64_t S = segment_offsets.size(0) - 1;
    const int64_t* offsets = segment_offsets.data_ptr<int64_t>();
    TORCH_CHECK(offsets[0] >= 0 && offsets[S] <= T,
                "segment offsets out of bounds");

    const float* Q_data = Q.data_ptr<float>();
    const float* K_data = K.data_ptr<float>();
    const float* V_data = V.data_ptr<float>();

    const int H = (int)num_heads;
    const int D = HEAD_DIM;
    // Output layout: [T, H, D]; row stride in the head-dim dimension is H*D.
    auto O = torch::zeros({T, H, D}, Q.options());
    float* O_data = O.data_ptr<float>();
    const int O_row_stride = H * D;

    struct SegWork { int32_t head; int32_t start; int32_t len; };
    std::vector<SegWork> works;
    works.reserve((size_t)BH * (size_t)S);
    int max_seg_len = 0;
    for (int64_t h = 0; h < BH; h++) {
        for (int64_t s = 0; s < S; s++) {
            int64_t st = offsets[s];
            int64_t en = offsets[s + 1];
            int64_t len = en - st;
            if (len <= 0) continue;
            works.push_back({(int32_t)h, (int32_t)st, (int32_t)len});
            if ((int)len > max_seg_len) max_seg_len = (int)len;
        }
    }
    const int num_works = (int)works.size();
    if (num_works == 0) return O;

    std::sort(works.begin(), works.end(),
        [](const SegWork& a, const SegWork& b) { return a.len > b.len; });

    static int cached_socket = -1;
    static int cached_base_core = -1;
    if (cached_socket < 0) {
        int cpu = sched_getcpu();
        cached_socket = (cpu >= 20) ? 1 : 0;
        cached_base_core = cached_socket * 20;
    }

    const int omp_threads = std::min(num_works, 20);
    const int saved_threads = at::get_num_threads();
    at::set_num_threads(1);

    const float scale_f = (float)scale;
    const int64_t ws_needed = ws_size_for_kv(max_seg_len);
    const int64_t scratch_needed = std::max<int64_t>(max_seg_len, 1);

    #pragma omp parallel num_threads(omp_threads)
    {
        int tid = omp_get_thread_num();

        static thread_local bool pinned = false;
        if (!pinned) {
            pin_thread_to_core(cached_base_core + tid);
            pinned = true;
        }

        static thread_local std::vector<float> tls_ws;
        static thread_local std::vector<float> tls_scratch;
        if ((int64_t)tls_ws.size() < ws_needed) tls_ws.resize(ws_needed);
        if ((int64_t)tls_scratch.size() < scratch_needed) tls_scratch.resize(scratch_needed);
        float* workspace = tls_ws.data();
        float* scratch   = tls_scratch.data();

        #pragma omp for schedule(dynamic, 1) nowait
        for (int i = 0; i < num_works; i++) {
            const SegWork w = works[i];
            const int64_t in_base  = ((int64_t)w.head * T + (int64_t)w.start) * D;
            // Output base for this (head, segment): row w.start of [T, H, D],
            // column w.head * D. Per-row stride is H*D.
            const int64_t out_base = (int64_t)w.start * O_row_stride + (int64_t)w.head * D;

            const float* Q_seg = Q_data + in_base;
            const float* K_seg = K_data + in_base;
            const float* V_seg = V_data + in_base;
            float*       O_seg = O_data + out_base;

            const int T_seg     = (int)w.len;
            const int T_aligned = (T_seg / MR) * MR;

            if (T_aligned > 0) {
                cpu_flash_attention_head_scaled(
                    Q_seg, K_seg, V_seg, O_seg,
                    workspace, T_aligned, T_seg, scale_f, O_row_stride);
            }
            if (T_aligned < T_seg) {
                cpu_attention_segment_tail_rows(
                    Q_seg, K_seg, V_seg, O_seg,
                    scratch, T_aligned, T_seg, T_seg, scale_f, O_row_stride);
            }
        }
    }

    at::set_num_threads(saved_threads);
    return O;
}

// ============================================================================
// fused_apply_rope_qk — single dispatch replacement for
// esm.rotary_embedding.apply_rotary_pos_emb applied to both Q and K.
// ============================================================================
std::vector<torch::Tensor> fused_apply_rope_qk(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor inv_freq,
    torch::Tensor position_ids)
{
    TORCH_CHECK(Q.dim() == 3 && K.dim() == 3,
                "Q/K must be 3D [BH, T, D]");
    TORCH_CHECK(Q.sizes() == K.sizes(),
                "Q and K must have identical shape");
    TORCH_CHECK(Q.scalar_type() == at::kFloat &&
                K.scalar_type() == at::kFloat,
                "Q/K must be float32");
    TORCH_CHECK(inv_freq.dim() == 1,
                "inv_freq must be 1D [D/2]");
    TORCH_CHECK(position_ids.dim() == 1,
                "position_ids must be 1D [T]");
    TORCH_CHECK(position_ids.size(0) == Q.size(1),
                "position_ids length must match T");

    Q = Q.contiguous();
    K = K.contiguous();

    torch::Tensor inv_freq_f = inv_freq.to(at::kFloat).contiguous();
    torch::Tensor pos_i64    = position_ids.to(at::kLong).contiguous();

    const int BH     = (int)Q.size(0);
    const int T      = (int)Q.size(1);
    const int D      = (int)Q.size(2);
    const int D_half = D / 2;
    TORCH_CHECK(D_half * 2 == D, "head_dim must be even");
    TORCH_CHECK(inv_freq_f.size(0) == D_half,
                "inv_freq must have D/2 entries; got ",
                inv_freq_f.size(0), " vs D/2=", D_half);

    auto Q_out = torch::empty_like(Q);
    auto K_out = torch::empty_like(K);

    // Cos / sin tables are small (T × D/2 × 4 bytes; typically under 1MB).
    std::vector<float> cos_table((int64_t)T * D_half);
    std::vector<float> sin_table((int64_t)T * D_half);
    rope_fill_cos_sin_tables(
        pos_i64.data_ptr<int64_t>(),
        inv_freq_f.data_ptr<float>(),
        cos_table.data(), sin_table.data(),
        T, D_half);

    const float* Q_data = Q.data_ptr<float>();
    const float* K_data = K.data_ptr<float>();
    float*       Qo     = Q_out.data_ptr<float>();
    float*       Ko     = K_out.data_ptr<float>();

    // Parallelism: flatten (bh, t) work items; each item is two AVX-512
    // micro-calls (Q row + K row). Use OpenMP with the existing thread pool.
    const int total = BH * T;
    const int saved_threads = at::get_num_threads();
    const int omp_threads = std::min(total, 20);
    at::set_num_threads(1);

    #pragma omp parallel for num_threads(omp_threads) schedule(static)
    for (int idx = 0; idx < total; ++idx) {
        const int bh = idx / T;
        const int t  = idx % T;
        const float* co_row = cos_table.data() + (int64_t)t * D_half;
        const float* si_row = sin_table.data() + (int64_t)t * D_half;
        const int64_t off = ((int64_t)bh * T + t) * D;
        rope_apply_row_avx512(Q_data + off, Qo + off, co_row, si_row, D_half);
        rope_apply_row_avx512(K_data + off, Ko + off, co_row, si_row, D_half);
    }

    at::set_num_threads(saved_threads);
    return {Q_out, K_out};
}

// ============================================================================
// fused_qkv_split_rope — single dispatch replacement for
// "view + unbind + 3× permute/reshape + _segment_rotary" on the raw
// QKV linear output used by the packed fastpath.
//
// Input layout (bsz==1 fastpath):
//   qkv:          [T, 1, 3*H*D]  contiguous fp32
//   inv_freq:     [D/2]          fp32-castable
//   position_ids: [T]            int64-castable
//
// Outputs:
//   Q, K, V: each [H, T, D] fp32 contiguous.  Q and K have RoPE already
//   applied; V is a straight gather.
// ============================================================================
std::vector<torch::Tensor> fused_qkv_split_rope(
    torch::Tensor qkv,
    torch::Tensor inv_freq,
    torch::Tensor position_ids,
    int64_t num_heads,
    int64_t head_dim)
{
    TORCH_CHECK(qkv.scalar_type() == at::kFloat, "qkv must be float32");
    TORCH_CHECK(qkv.dim() == 3 || qkv.dim() == 2,
                "qkv must be [T,1,3*E] or [T,3*E]");
    TORCH_CHECK(head_dim > 0 && (head_dim % 2) == 0, "head_dim must be even");
    TORCH_CHECK(num_heads > 0, "num_heads must be positive");

    qkv = qkv.contiguous();
    const int H = (int)num_heads;
    const int D = (int)head_dim;
    const int E = H * D;

    int T;
    if (qkv.dim() == 3) {
        TORCH_CHECK(qkv.size(1) == 1, "bsz must be 1 for this fastpath");
        TORCH_CHECK(qkv.size(2) == (int64_t)(3 * E),
                    "qkv last dim must equal 3*H*D; got ",
                    qkv.size(2), " vs 3*H*D=", 3 * E);
        T = (int)qkv.size(0);
    } else {
        TORCH_CHECK(qkv.size(1) == (int64_t)(3 * E),
                    "qkv last dim must equal 3*H*D");
        T = (int)qkv.size(0);
    }

    TORCH_CHECK(position_ids.dim() == 1 && position_ids.size(0) == T,
                "position_ids must be 1D of length T");
    TORCH_CHECK(inv_freq.dim() == 1 && inv_freq.size(0) == D / 2,
                "inv_freq must have D/2 entries");

    auto inv_f  = inv_freq.to(at::kFloat).contiguous();
    auto pos_i  = position_ids.to(at::kLong).contiguous();

    auto Q = torch::empty({H, T, D}, qkv.options());
    auto K = torch::empty({H, T, D}, qkv.options());
    auto V = torch::empty({H, T, D}, qkv.options());

    const int D_half = D / 2;
    std::vector<float> cos_table((int64_t)T * D_half);
    std::vector<float> sin_table((int64_t)T * D_half);
    rope_fill_cos_sin_tables(
        pos_i.data_ptr<int64_t>(),
        inv_f.data_ptr<float>(),
        cos_table.data(), sin_table.data(),
        T, D_half);

    const float* qkv_data = qkv.data_ptr<float>();
    float* Qd = Q.data_ptr<float>();
    float* Kd = K.data_ptr<float>();
    float* Vd = V.data_ptr<float>();

    const int total = H * T;
    const int omp_threads = std::min(total, 20);
    const int saved_threads = at::get_num_threads();
    at::set_num_threads(1);

    #pragma omp parallel num_threads(omp_threads)
    {
        fused_qkv_split_rope_kernel(
            qkv_data, Qd, Kd, Vd,
            cos_table.data(), sin_table.data(),
            T, H, D);
    }

    at::set_num_threads(saved_threads);
    return {Q, K, V};
}

TORCH_LIBRARY(accesm, m) {
    m.def("fused_attention(Tensor Q, Tensor K, Tensor V, Tensor? mask, int num_heads) -> Tensor");
    m.def("fused_segmented_attention(Tensor Q, Tensor K, Tensor V, "
          "Tensor segment_offsets, int num_heads, float scale) -> Tensor");
    m.def("fused_segmented_attention_thd(Tensor Q, Tensor K, Tensor V, "
          "Tensor segment_offsets, int num_heads, float scale) -> Tensor");
    m.def("fused_apply_rope_qk(Tensor Q, Tensor K, Tensor inv_freq, "
          "Tensor position_ids) -> Tensor[]");
    m.def("fused_qkv_split_rope(Tensor qkv, Tensor inv_freq, Tensor position_ids, "
          "int num_heads, int head_dim) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(accesm, CPU, m) {
    m.impl("fused_attention", &fused_attention_forward);
    m.impl("fused_segmented_attention", &fused_segmented_attention);
    m.impl("fused_segmented_attention_thd", &fused_segmented_attention_thd);
    m.impl("fused_apply_rope_qk", &fused_apply_rope_qk);
    m.impl("fused_qkv_split_rope", &fused_qkv_split_rope);
}

// ============================================================================
// Pybind11 module — alternative import path: import accesm_ops
// ============================================================================

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_attention",
          &fused_attention_forward,
          "AccESM fused attention (Q·K^T → softmax → S·V) with AVX-512",
          py::arg("Q"),
          py::arg("K"),
          py::arg("V"),
          py::arg("key_padding_mask") = c10::nullopt,
          py::arg("num_heads") = 20);

    m.def("fused_segmented_attention",
          &fused_segmented_attention,
          "AccESM fused segmented flash attention — single-dispatch variable-length "
          "attention with softmax scale folded into K packing.",
          py::arg("Q"),
          py::arg("K"),
          py::arg("V"),
          py::arg("segment_offsets"),
          py::arg("num_heads") = 20,
          py::arg("scale") = 1.0 / 8.0);

    m.def("fused_apply_rope_qk",
          &fused_apply_rope_qk,
          "AccESM single-dispatch RoPE applied to Q and K: "
          "replaces (x*cos) + (rotate_half(x)*sin) for Q and K.",
          py::arg("Q"),
          py::arg("K"),
          py::arg("inv_freq"),
          py::arg("position_ids"));

    m.def("fused_segmented_attention_thd",
          &fused_segmented_attention_thd,
          "AccESM fused segmented flash attention with [T, H, D] output "
          "layout — lets the caller skip the final attn-output transpose.",
          py::arg("Q"),
          py::arg("K"),
          py::arg("V"),
          py::arg("segment_offsets"),
          py::arg("num_heads"),
          py::arg("scale") = 1.0 / 8.0);

    m.def("fused_qkv_split_rope",
          &fused_qkv_split_rope,
          "AccESM fused QKV split + permute + RoPE for the packed bsz=1 "
          "fastpath. Takes raw qkv [T,1,3*H*D] and returns Q,K,V each "
          "[H,T,D] with RoPE applied to Q/K.",
          py::arg("qkv"),
          py::arg("inv_freq"),
          py::arg("position_ids"),
          py::arg("num_heads"),
          py::arg("head_dim"));

    m.def("configure_numa", [](int socket_id) {
        int base_core = socket_id * 20;
        pin_thread_to_core(base_core);
        return base_core;
    }, "Pin main thread to a NUMA node (0 or 1)");
}
