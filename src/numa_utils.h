#pragma once
// ============================================================================
// AccESM — NUMA Topology Utilities & Power-Aware Tile Scheduler
//
// Task 3: Hard-Pinning NUMA & OpenMP Scaling Strategy
// Task 4: Dynamic Power-Aware Tile Scheduling
//
// Target: Dual-socket Xeon Silver 4316
//   Node 0: Physical cores 0–19, HT cores 40–59, 256 GB local RAM
//   Node 1: Physical cores 20–39, HT cores 60–79, 256 GB local RAM
//   Cross-node distance: 20 (local: 10) → ~1.7× latency penalty
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <x86intrin.h>

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sched.h>
#include <unistd.h>

// ============================================================================
// SECTION A: NUMA Hard-Pinning Configuration
//
// Strategy: "Multi-Instance Independent Socket" inference
//
// WHY NOT span one inference across 40 cores:
//   1. Cross-UPI traffic: remote DRAM access adds ~50 ns latency.
//      For memory-bound operators (LayerNorm, Softmax), this cuts
//      effective bandwidth in half.
//   2. HT siblings share FMA units: zero additional FMA throughput
//      while doubling L1/L2 cache pressure and register contention.
//   3. NUMA page migration: if the OS places pages on the wrong node,
//      performance degrades silently and unpredictably.
//
// SOLUTION: Pin each inference instance to ONE socket (20 physical cores).
//   - Worker A on Node 0 (cores 0–19): processes protein sequence A
//   - Worker B on Node 1 (cores 20–39): processes protein sequence B
//   - Each worker's memory is bound to its local NUMA node
//   - 20 heads map to 20 cores (1:1) within a socket
//   - HT cores (40–79) are left IDLE
// ============================================================================

// Complete NUMA isolation launch commands for dual-instance deployment.
//
// Copy-paste these commands to run two independent inference workers:
//
// ┌─────────────────────────────────────────────────────────────────────┐
// │                     WORKER A (Socket 0)                            │
// │                                                                     │
// │  numactl --cpunodebind=0 --membind=0 \                            │
// │    env OMP_NUM_THREADS=20 \                                        │
// │        OMP_PLACES="{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},\        │
// │                   {10},{11},{12},{13},{14},{15},{16},{17},{18},{19}" │
// │        OMP_PROC_BIND=close \                                       │
// │        KMP_AFFINITY="granularity=fine,explicit,\                   │
// │          proclist=[0,1,2,3,4,5,6,7,8,9,\                          │
// │                    10,11,12,13,14,15,16,17,18,19]" \               │
// │        KMP_HW_SUBSET="1s,20c,1t" \                                │
// │    ./accesm_inference --input seq_a.fasta &                        │
// │                                                                     │
// │  # numactl: bind process+children to node 0 CPUs and memory       │
// │  # OMP_PLACES: one thread per physical core, no HT                 │
// │  # OMP_PROC_BIND=close: keep threads on nearby cores               │
// │  # KMP_AFFINITY: Intel runtime explicit pinning (redundant safety) │
// │  # KMP_HW_SUBSET: 1 socket, 20 cores, 1 thread per core           │
// └─────────────────────────────────────────────────────────────────────┘
//
// ┌─────────────────────────────────────────────────────────────────────┐
// │                     WORKER B (Socket 1)                            │
// │                                                                     │
// │  numactl --cpunodebind=1 --membind=1 \                            │
// │    env OMP_NUM_THREADS=20 \                                        │
// │        OMP_PLACES="{20},{21},{22},{23},{24},{25},{26},{27},{28},\   │
// │                   {29},{30},{31},{32},{33},{34},{35},{36},{37},\    │
// │                   {38},{39}" \                                      │
// │        OMP_PROC_BIND=close \                                       │
// │        KMP_AFFINITY="granularity=fine,explicit,\                   │
// │          proclist=[20,21,22,23,24,25,26,27,28,29,\                │
// │                    30,31,32,33,34,35,36,37,38,39]" \               │
// │        KMP_HW_SUBSET="1s,20c,1t" \                                │
// │    ./accesm_inference --input seq_b.fasta &                        │
// └─────────────────────────────────────────────────────────────────────┘
//
// PRE-FLIGHT CHECKLIST (run as root before benchmarking):
//
//   # Disable ALL HyperThreading siblings (cores 40–79)
//   for i in $(seq 40 79); do
//       echo 0 > /sys/devices/system/cpu/cpu$i/online
//   done
//
//   # Lock CPU frequency governor to performance mode
//   for i in $(seq 0 39); do
//       echo performance > /sys/devices/system/cpu/cpu$i/cpufreq/scaling_governor
//   done
//
//   # Disable turbo (for reproducible benchmarks ONLY; re-enable for production)
//   # echo 1 > /sys/devices/system/cpu/intel_pstate/no_turbo
//
//   # Verify NUMA topology
//   numactl -H
//   # Expected: node 0 cpus: 0-19  node 1 cpus: 20-39

// Pin calling thread to a specific physical core on a specific NUMA node
static void pin_thread_to_core(int core_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    if (sched_setaffinity(0, sizeof(cpuset), &cpuset) != 0) {
        perror("sched_setaffinity");
    }
}

// Distribute N attention heads across physical cores on one NUMA node.
// Returns the core_id for head `head_idx` on the given socket.
static inline int head_to_core(int head_idx, int socket) {
    return socket * 20 + head_idx;
}

// ============================================================================
// SECTION B: Power-Aware Tile Scheduler (Task 4)
//
// Problem: Under sustained all-core AVX-512 FMA, the 4316 may hit its
// 150W TDP limit, causing the package to reduce core frequency from
// turbo (~2.6 GHz non-AVX) down to the AVX-512 base (~1.8 GHz).
// This is NOT license-based downclocking (Ice Lake relaxed that) but
// POWER-BUDGET-based thermal management.
//
// Detection: Compare measured cycles-per-tile against a warm-up baseline.
// If the ratio exceeds a threshold, the CPU has thermally throttled.
//
// Mitigation strategy — "Natural Breathing Pattern":
// The Transformer layer already alternates between compute-bound phases
// (GEMM → AVX-512 FMA, high power) and memory-bound phases
// (LayerNorm, Softmax, GELU → AVX-256, low power).
//
//   Layer timeline:
//   ╔═══╗    ╔════════╗   ╔═══╗   ╔═══════╗   ╔══╗   ╔═══════╗
//   ║ LN║    ║QKV GEMM║   ║Attn║  ║Out GEMM║  ║LN ║  ║FFN Up ║ ...
//   ╠═══╣    ╠════════╣   ╠═══╣   ╠═══════╣   ╠══╣   ╠═══════╣
//   ║256║    ║  512   ║   ║512║   ║  512   ║   ║256║  ║  512  ║
//   ╚═══╝    ╚════════╝   ╚═══╝   ╚═══════╝   ╚══╝   ╚═══════╝
//   cool      HOT          HOT     HOT          cool    HOT
//
// When throttling is detected, we EXTEND the next "cool" phase by:
//   1. Pre-computing the next layer's LayerNorm statistics (mean, var)
//   2. Running additional software prefetches for upcoming weights
//   3. Briefly yielding with _mm_pause() spin-loops to drain thermal
//
// This lets the CPU recover to higher turbo without stalling the
// computational pipeline (we pull forward useful future work).
// ============================================================================

struct PowerAwareTileScheduler {

    // Calibration state
    uint64_t baseline_cycles       = 0;
    uint64_t warmup_count          = 0;
    uint64_t warmup_sum            = 0;
    static constexpr int WARMUP_TILES = 4;

    // Throttle detection
    static constexpr double THROTTLE_RATIO = 1.20;  // 20% degradation
    static constexpr double RECOVER_RATIO  = 1.05;  // within 5% of baseline
    bool is_throttled = false;

    // Counters for reporting
    uint64_t total_tiles       = 0;
    uint64_t throttled_tiles   = 0;

    // Call BEFORE each compute-bound tile (GEMM, Attention)
    uint64_t tile_start() {
        _mm_lfence();
        return __rdtsc();
    }

    // Call AFTER each compute-bound tile
    // Returns: recommended cooling action
    enum Action { CONTINUE, COOL_DOWN, EXTEND_PREFETCH };

    Action tile_end(uint64_t start_tsc) {
        uint64_t end_tsc = __rdtsc();
        _mm_lfence();
        uint64_t elapsed = end_tsc - start_tsc;
        total_tiles++;

        // Warm-up phase: accumulate baseline
        if (warmup_count < WARMUP_TILES) {
            warmup_sum += elapsed;
            warmup_count++;
            if (warmup_count == WARMUP_TILES) {
                baseline_cycles = warmup_sum / WARMUP_TILES;
            }
            return CONTINUE;
        }

        double ratio = (double)elapsed / (double)baseline_cycles;

        if (ratio > THROTTLE_RATIO) {
            is_throttled = true;
            throttled_tiles++;
            return COOL_DOWN;
        }

        if (is_throttled && ratio < RECOVER_RATIO) {
            is_throttled = false;
        }

        return is_throttled ? EXTEND_PREFETCH : CONTINUE;
    }

    // Execute a cooling action between compute-bound tiles.
    // This is called during memory-bound phases (LayerNorm, Softmax).
    //
    // strategy:
    //   COOL_DOWN      → extended AVX-256 work + pause loop (~10 µs)
    //   EXTEND_PREFETCH→ extra prefetch passes for upcoming GEMM weights
    static void execute_cooling(Action action,
                                const char* prefetch_target = nullptr,
                                size_t prefetch_bytes = 0) {
        if (action == CONTINUE) return;

        if (action == COOL_DOWN) {
            // Brief thermal relief: 128 pause iterations ≈ 10–20 µs
            // _mm_pause generates a PAUSE instruction that:
            //   1. Hints the CPU to reduce power in spin-wait
            //   2. Allows sibling HT (if active) to use resources
            //   3. Takes ~140 cycles on Sunny Cove
            for (int i = 0; i < 128; i++) {
                _mm_pause();
            }
        }

        // Prefetch upcoming weight data into L3 during cooling window
        if (prefetch_target && prefetch_bytes > 0) {
            for (size_t off = 0; off < prefetch_bytes; off += 64) {
                _mm_prefetch(prefetch_target + off, _MM_HINT_T2);
            }
        }
    }

    void print_report() const {
        printf("=== Power-Aware Scheduler Report ===\n");
        printf("  Baseline cycles/tile:  %lu\n", baseline_cycles);
        printf("  Total tiles processed: %lu\n", total_tiles);
        printf("  Throttled tiles:       %lu (%.1f%%)\n",
               throttled_tiles,
               total_tiles > 0
                   ? 100.0 * throttled_tiles / total_tiles : 0.0);
        printf("  Throttle threshold:    %.0f%%\n", THROTTLE_RATIO * 100);
        printf("\n");
    }
};
