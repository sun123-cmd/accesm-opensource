#!/bin/bash
# ============================================================================
# AccESM — Hardware Performance Counter Profiling Commands
#
# Task 2: Prove architectural claims via perf stat / perf record
#
# Target: Intel Xeon Silver 4316 (Ice Lake-SP)
# Events: Cache hierarchy, AVX-512 FMA utilization, core frequency
#
# Usage:
#   # Full profiling suite (run as root or with perf permissions)
#   sudo bash experiments/perf_profile.sh
#
#   # Or grant perf access to current user:
#   echo 0 | sudo tee /proc/sys/kernel/perf_event_paranoid
#   echo 0 | sudo tee /proc/sys/kernel/kptr_restrict
#   bash experiments/perf_profile.sh
# ============================================================================

set -euo pipefail

BENCH_BIN="./bench_qkt"
OUTPUT_DIR="experiments/perf_results"
CORE=0  # Pin to core 0 for single-core profiling

mkdir -p "$OUTPUT_DIR"

echo "=============================================="
echo "AccESM Hardware Performance Counter Profiling"
echo "=============================================="
echo "Target binary: $BENCH_BIN"
echo "Pinned to core: $CORE"
echo ""

# Check if bench_qkt is built
if [ ! -f "$BENCH_BIN" ]; then
    echo "Building bench_qkt..."
    make CXX=g++ bench_qkt
fi

# ============================================================================
# Profile 1: Cache Hierarchy — L1D / L2 / L3 Hit & Miss Rates
#
# Purpose: Prove that CPU-FlashAttention's 256×256 tiling keeps the
# working set in L2 (< 1.25 MB), and the micro-kernel's 10 KB footprint
# stays in L1D (< 48 KB).
#
# Key evidence:
#   - L1D hit rate > 95% during micro-kernel inner loop
#   - L2 hit rate > 90% during attention tile computation
#   - L3 miss rate drastically reduced vs. materialized attention baseline
# ============================================================================

echo "--- Profile 1: Cache Hierarchy ---"
perf stat -e \
    cache-references,\
    cache-misses,\
    L1-dcache-loads,\
    L1-dcache-load-misses,\
    l2_rqsts.all_demand_data_rd,\
    l2_rqsts.demand_data_rd_miss,\
    LLC-loads,\
    LLC-load-misses,\
    mem_load_retired.l1_hit,\
    mem_load_retired.l2_hit,\
    mem_load_retired.l3_hit,\
    mem_load_retired.l3_miss \
    -C "$CORE" \
    -o "$OUTPUT_DIR/cache_profile.txt" \
    taskset -c "$CORE" "$BENCH_BIN" "$CORE" \
    2>&1 | tee "$OUTPUT_DIR/cache_profile_stdout.txt"

echo ""

# ============================================================================
# Profile 2: AVX-512 FP Arithmetic Intensity
#
# Purpose: Prove that our micro-kernel achieves near-100% AVX-512 FMA
# utilization and that scalar/256-bit FP operations are minimized.
#
# Key events:
#   FP_ARITH_INST_RETIRED.512B_PACKED_SINGLE — 512-bit FP32 ops (FMA)
#   FP_ARITH_INST_RETIRED.256B_PACKED_SINGLE — 256-bit FP32 ops (should be ~0)
#   FP_ARITH_INST_RETIRED.SCALAR_SINGLE      — scalar FP ops (should be ~0)
#
# SIMD utilization ratio:
#   η = 512B_count × 32 / (512B × 32 + 256B × 16 + scalar × 2)
#   Target: η > 0.95
# ============================================================================

echo "--- Profile 2: AVX-512 FP Arithmetic Intensity ---"
perf stat -e \
    fp_arith_inst_retired.512b_packed_single,\
    fp_arith_inst_retired.256b_packed_single,\
    fp_arith_inst_retired.scalar_single,\
    fp_arith_inst_retired.512b_packed_double,\
    instructions,\
    cycles \
    -C "$CORE" \
    -o "$OUTPUT_DIR/avx512_profile.txt" \
    taskset -c "$CORE" "$BENCH_BIN" "$CORE" \
    2>&1 | tee "$OUTPUT_DIR/avx512_profile_stdout.txt"

echo ""

# ============================================================================
# Profile 3: Core Frequency & TDP Downclocking
#
# Purpose: Track the actual core frequency during sustained AVX-512 FMA
# workloads to quantify the Ice Lake-SP thermal/power-based frequency
# reduction (distinct from license-based downclocking).
#
# Method: Compare unhalted thread cycles (actual) vs reference TSC cycles
# (fixed-frequency). The ratio reveals the average operating frequency:
#   f_actual = f_reference × (CPU_CLK_UNHALTED.THREAD / CPU_CLK_UNHALTED.REF_TSC)
#
# For Ice Lake 4316 (base 2.3 GHz):
#   - Non-AVX all-core: expect ~2.5–2.7 GHz
#   - AVX-512 sustained: expect ~1.8–2.1 GHz
# ============================================================================

echo "--- Profile 3: Core Frequency & TDP Tracking ---"
perf stat -e \
    cpu_clk_unhalted.thread,\
    cpu_clk_unhalted.ref_tsc,\
    cpu-clock,\
    task-clock,\
    power/energy-pkg/,\
    power/energy-cores/ \
    -C "$CORE" \
    -o "$OUTPUT_DIR/frequency_profile.txt" \
    taskset -c "$CORE" "$BENCH_BIN" "$CORE" \
    2>&1 | tee "$OUTPUT_DIR/frequency_profile_stdout.txt"

echo ""

# ============================================================================
# Profile 4: Combined Roofline Data Collection
#
# Collects ALL events needed to construct a per-operator Roofline model.
# Uses multiplexing (perf stat handles >4 events via time-slicing).
# ============================================================================

echo "--- Profile 4: Full Roofline Data ---"
perf stat -e \
    fp_arith_inst_retired.512b_packed_single,\
    fp_arith_inst_retired.256b_packed_single,\
    fp_arith_inst_retired.scalar_single,\
    mem_load_retired.l1_hit,\
    mem_load_retired.l2_hit,\
    mem_load_retired.l3_hit,\
    mem_load_retired.l3_miss,\
    cpu_clk_unhalted.thread,\
    cpu_clk_unhalted.ref_tsc,\
    instructions,\
    cycles \
    -C "$CORE" \
    -o "$OUTPUT_DIR/roofline_profile.txt" \
    taskset -c "$CORE" "$BENCH_BIN" "$CORE" \
    2>&1 | tee "$OUTPUT_DIR/roofline_profile_stdout.txt"

echo ""
echo "=============================================="
echo "All profiles complete. Results in: $OUTPUT_DIR/"
echo ""
echo "Post-processing tips:"
echo "  # Compute SIMD utilization ratio:"
echo '  grep 512b_packed_single perf_results/avx512_profile.txt'
echo ""
echo "  # Compute actual frequency:"
echo '  # f_actual = 2.3 GHz × (THREAD / REF_TSC)'
echo '  grep cpu_clk_unhalted perf_results/frequency_profile.txt'
echo ""
echo "  # Compute L2 hit rate:"
echo '  # L2_hit_rate = l2_hit / (l2_hit + l2_miss)'
echo '  grep l2_rqsts perf_results/cache_profile.txt'
echo "=============================================="
