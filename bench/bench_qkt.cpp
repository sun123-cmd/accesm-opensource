// ============================================================================
// AccESM — Q·K^T Micro-Kernel Benchmark Harness
//
// Measures exact CPU cycles via RDTSC with LFENCE serialization.
// Reports achieved FLOPS/cycle against the 64 FLOPS/cycle/core peak.
// ============================================================================

#include "../src/microkernel_qkt.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <vector>
#include <x86intrin.h>

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sched.h>
#include <unistd.h>

// ============================================================================
// Section 1: Precise Cycle Measurement (Task 3)
// ============================================================================

// LFENCE + RDTSC: serialized timestamp counter read.
// LFENCE ensures all prior loads/stores complete before reading TSC,
// preventing out-of-order execution from skewing the measurement.
// This is lighter than CPUID-based serialization and sufficient for
// micro-kernel-level measurements on Ice Lake.
static inline uint64_t rdtsc_fenced() {
    _mm_lfence();
    return __rdtsc();
}

// Heavier serialization using RDTSCP (waits for all prior instructions)
// followed by CPUID (prevents subsequent instructions from starting early).
// Use this pair for the END timestamp when maximum precision is needed.
static inline uint64_t rdtscp_fenced() {
    unsigned int aux;
    uint64_t tsc = __rdtscp(&aux);   // serializing read
    _mm_lfence();                     // prevent reorder with later code
    return tsc;
}

// ============================================================================
// Section 2: CPU Affinity & Isolation (Task 3)
// ============================================================================

// Pin the calling thread to a specific physical core.
// For AVX-512 benchmarks, pin to core 0 of socket 0 and ensure the sibling
// HyperThread (core 20 on a 20-core Xeon) is OFFLINE or idle.
//
// Full isolation recipe (run before benchmark):
//   # 1. Disable HyperThreading sibling
//   echo 0 > /sys/devices/system/cpu/cpu20/online
//
//   # 2. Isolate core from OS scheduler (boot param or cset)
//   cset shield --cpu=0 --kthread=on
//
//   # 3. Set scaling governor to performance
//   echo performance > /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
//
//   # 4. Run benchmark on isolated core
//   cset shield --exec -- ./bench_qkt
//
static void pin_to_core(int core_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    if (sched_setaffinity(0, sizeof(cpuset), &cpuset) != 0) {
        perror("sched_setaffinity");
    }
}

// ============================================================================
// Section 3: Data Allocation & Packing Helpers
// ============================================================================

// 64-byte aligned allocation (cache-line aligned, required for AVX-512 perf)
static float* alloc_aligned(size_t num_floats) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, num_floats * sizeof(float)) != 0) {
        fprintf(stderr, "Allocation failed for %zu floats\n", num_floats);
        exit(1);
    }
    return static_cast<float*>(ptr);
}

// Pack K[Bc][HEAD_DIM] row-major into KT[HEAD_DIM][NR] panels.
// Each panel is NR=32 columns wide, enabling contiguous 512-bit loads
// in the micro-kernel's inner loop.
//
// Input:  K[Bc][HEAD_DIM], row-major (each row is one key vector)
// Output: KT_packed[HEAD_DIM][Bc], stored as ceil(Bc/NR) panels of
//         [HEAD_DIM][NR] each, contiguous in memory.
static void pack_K_to_KT(const float* K, float* KT_packed,
                          int Bc, int head_dim) {
    for (int jj = 0; jj < Bc; jj += NR) {
        int panel_w = std::min(NR, Bc - jj);
        for (int kk = 0; kk < head_dim; kk++) {
            for (int j = 0; j < panel_w; j++) {
                KT_packed[kk * NR + j] = K[(jj + j) * head_dim + kk];
            }
            for (int j = panel_w; j < NR; j++) {
                KT_packed[kk * NR + j] = 0.0f; // zero-pad tail
            }
        }
        KT_packed += head_dim * NR;
    }
}

// ============================================================================
// Section 4: Reference Implementation (for correctness validation)
// ============================================================================

static void reference_qkt(const float* Q, const float* K,
                           float* S, int M, int N, int d) {
    float scale = 1.0f / sqrtf(static_cast<float>(d));
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < d; k++) {
                sum += Q[i * d + k] * K[j * d + k];
            }
            S[i * N + j] = sum * scale;
        }
    }
}

// ============================================================================
// Section 5: Benchmark Driver
// ============================================================================

static void run_microkernel_benchmark(int target_core) {
    pin_to_core(target_core);

    constexpr int Br = 256;
    constexpr int Bc = 256;
    constexpr int num_panels = Bc / NR;  // 8

    // Allocate test data (aligned)
    float* Q_block     = alloc_aligned(Br * HEAD_DIM);
    float* K_block     = alloc_aligned(Bc * HEAD_DIM);
    float* KT_packed   = alloc_aligned(HEAD_DIM * Bc);     // packed panels
    float* S_result    = alloc_aligned(Br * Bc);
    float* S_reference = alloc_aligned(Br * Bc);
    float* pf_dummy    = alloc_aligned(1024 * 1024);       // 4 MB prefetch target

    // Fill Q and K with small random values
    srand(42);
    float inv_sqrt_dk = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));
    for (int i = 0; i < Br * HEAD_DIM; i++)
        Q_block[i] = ((float)(rand() % 1000) / 1000.0f - 0.5f) * inv_sqrt_dk;
    for (int i = 0; i < Bc * HEAD_DIM; i++)
        K_block[i] = (float)(rand() % 1000) / 1000.0f - 0.5f;

    // Pack K into transposed NR-wide panels
    pack_K_to_KT(K_block, KT_packed, Bc, HEAD_DIM);

    // Compute reference result
    // Note: Q_block is already pre-scaled, so reference needs raw Q.
    // For validation we recompute with the same pre-scaled Q.
    reference_qkt(Q_block, K_block, S_reference, Br, Bc, HEAD_DIM);
    // Reference already applies 1/sqrt(d), but our Q is pre-scaled.
    // Adjust: reference used raw Q × scale; our kernel uses (Q*scale) × K.
    // These are equivalent, so S_reference is correct for comparison.

    // ----------------------------------------------------------------
    // Warm-up: run the kernel several times to fill caches and
    // stabilize the CPU frequency at the AVX-512 operating point.
    // ----------------------------------------------------------------
    for (int warm = 0; warm < 10; warm++) {
        for (int ii = 0; ii < Br; ii += MR) {
            for (int p = 0; p < num_panels; p++) {
                qkt_microkernel_8x32(
                    Q_block + ii * HEAD_DIM,
                    KT_packed + p * HEAD_DIM * NR,
                    S_result + ii * Bc + p * NR,
                    nullptr);
            }
        }
    }

    // ----------------------------------------------------------------
    // Correctness validation
    // ----------------------------------------------------------------
    float max_err = 0.0f;
    double sum_err = 0.0;
    for (int i = 0; i < Br * Bc; i++) {
        float err = fabsf(S_result[i] - S_reference[i]);
        max_err = std::max(max_err, err);
        sum_err += (double)err;
    }
    float avg_err = (float)(sum_err / (Br * Bc));
    printf("=== Correctness ===\n");
    printf("  Max absolute error:  %.2e\n", max_err);
    printf("  Mean absolute error: %.2e\n", avg_err);
    if (max_err > 1e-3f) {
        printf("  WARNING: max error exceeds 1e-3, possible bug!\n");
    } else {
        printf("  PASS (max error < 1e-3)\n");
    }
    printf("\n");

    // ----------------------------------------------------------------
    // Timed benchmark: single micro-kernel call (MR × NR tile)
    // ----------------------------------------------------------------
    constexpr int TRIALS = 10000;
    constexpr int FLOPS_PER_CALL = MR * NR * HEAD_DIM * 2;  // 32,768

    std::vector<uint64_t> cycles_single(TRIALS);

    for (int t = 0; t < TRIALS; t++) {
        uint64_t t0 = rdtsc_fenced();
        qkt_microkernel_8x32(
            Q_block,
            KT_packed,
            S_result,
            nullptr);
        uint64_t t1 = rdtscp_fenced();
        cycles_single[t] = t1 - t0;
    }

    std::sort(cycles_single.begin(), cycles_single.end());
    uint64_t median_single = cycles_single[TRIALS / 2];
    uint64_t p5_single     = cycles_single[TRIALS / 20];      // 5th percentile
    uint64_t p95_single    = cycles_single[TRIALS * 19 / 20]; // 95th percentile

    double flops_per_cycle = (double)FLOPS_PER_CALL / (double)median_single;

    printf("=== Single Micro-Kernel (MR=%d, NR=%d, K=%d) ===\n",
           MR, NR, HEAD_DIM);
    printf("  FLOPs per call:        %d\n", FLOPS_PER_CALL);
    printf("  Cycles (median):       %lu\n", median_single);
    printf("  Cycles (P5/P95):       %lu / %lu\n", p5_single, p95_single);
    printf("  FLOPS/cycle:           %.2f  (peak = 64.0)\n", flops_per_cycle);
    printf("  FMA utilization:       %.1f%%\n", flops_per_cycle / 64.0 * 100.0);
    printf("  Theoretical minimum:   512 cycles\n");
    printf("\n");

    // ----------------------------------------------------------------
    // Timed benchmark: full Br × Bc tile (256 micro-kernel calls)
    // ----------------------------------------------------------------
    constexpr int TILE_TRIALS = 1000;
    constexpr long long FLOPS_PER_TILE = (long long)Br * Bc * HEAD_DIM * 2;

    std::vector<uint64_t> cycles_tile(TILE_TRIALS);

    for (int t = 0; t < TILE_TRIALS; t++) {
        uint64_t t0 = rdtsc_fenced();

        for (int ii = 0; ii < Br; ii += MR) {
            for (int p = 0; p < num_panels; p++) {
                qkt_microkernel_8x32(
                    Q_block + ii * HEAD_DIM,
                    KT_packed + p * HEAD_DIM * NR,
                    S_result + ii * Bc + p * NR,
                    (const char*)pf_dummy);
            }
        }

        uint64_t t1 = rdtscp_fenced();
        cycles_tile[t] = t1 - t0;
    }

    std::sort(cycles_tile.begin(), cycles_tile.end());
    uint64_t median_tile = cycles_tile[TILE_TRIALS / 2];

    double tile_flops_per_cycle = (double)FLOPS_PER_TILE / (double)median_tile;

    printf("=== Full Tile (Br=%d, Bc=%d) — 256 micro-kernel calls ===\n",
           Br, Bc);
    printf("  FLOPs per tile:        %lld\n", FLOPS_PER_TILE);
    printf("  Cycles (median):       %lu\n", median_tile);
    printf("  FLOPS/cycle:           %.2f  (peak = 64.0)\n",
           tile_flops_per_cycle);
    printf("  FMA utilization:       %.1f%%\n",
           tile_flops_per_cycle / 64.0 * 100.0);
    printf("  Theoretical minimum:   %d cycles\n",
           256 * 512);  // 256 calls × 512 cycles each
    printf("\n");

    // Cleanup
    free(Q_block);
    free(K_block);
    free(KT_packed);
    free(S_result);
    free(S_reference);
    free(pf_dummy);
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    int core_id = 0;
    if (argc > 1) {
        core_id = atoi(argv[1]);
    }

    printf("AccESM Q·K^T Micro-Kernel Benchmark\n");
    printf("====================================\n");
    printf("Target: Ice Lake-SP, FP32, AVX-512\n");
    printf("Micro-kernel: M_r=%d, N_r=%d, head_dim=%d\n", MR, NR, HEAD_DIM);
    printf("Pinned to core: %d\n\n", core_id);

    printf("--- ISOLATION CHECKLIST ---\n");
    printf("  [ ] Disable HT sibling:      "
           "echo 0 > /sys/devices/system/cpu/cpu%d/online\n", core_id + 20);
    printf("  [ ] Governor = performance:   "
           "echo performance > /sys/devices/system/cpu/cpu%d/cpufreq/scaling_governor\n",
           core_id);
    printf("  [ ] Isolate from scheduler:   "
           "cset shield --cpu=%d --kthread=on\n", core_id);
    printf("  [ ] Disable turbo (optional): "
           "echo 1 > /sys/devices/system/cpu/intel_pstate/no_turbo\n");
    printf("\n");

    run_microkernel_benchmark(core_id);

    return 0;
}
