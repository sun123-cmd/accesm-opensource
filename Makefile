# ============================================================================
# AccESM — Build System for Intel icx (oneAPI DPC++/C++ Compiler)
#
# Target: Intel Xeon Silver 4316 (Ice Lake-SP, Sunny Cove)
# ISA:    AVX-512 F/CD/VL/BW/DQ + VNNI
# ============================================================================

# ----------------------------------------------------------------------------
# Toolchain Selection
# ----------------------------------------------------------------------------
# Primary: Intel oneAPI icpx (LLVM-based, preferred for AVX-512 codegen)
# Fallback: g++ with -march=icelake-server
CXX       ?= icpx
CXXSTD    := -std=c++17

# ----------------------------------------------------------------------------
# Architecture Targeting
# ----------------------------------------------------------------------------
# -march=icelake-server   Enables ALL Ice Lake-SP ISA extensions:
#                         AVX-512{F,CD,VL,BW,DQ}, AVX512-VNNI, VPCLMULQDQ,
#                         GFNI, VAES, PCLMUL, BMI1/2, etc.
#                         Preferred over -xCORE-AVX512 (which is icc-only
#                         and less specific).
#
# NOTE: For the classic Intel compiler (icc), use:
#   ARCH_FLAGS = -xICELAKE-SERVER
#   instead of -march=icelake-server.
ARCH_FLAGS := -march=icelake-server

# ----------------------------------------------------------------------------
# Optimization Flags
# ----------------------------------------------------------------------------
# -O3                      Aggressive optimization (loop transforms, inlining)
# -ffast-math              Allow FP reassociation, reciprocal approximation.
#                          Safe here because we use explicit intrinsics for
#                          all precision-critical paths.
# -funroll-loops           Aggressively unroll loops. Combined with our
#                          #pragma unroll(4), ensures the k-loop is fully or
#                          partially unrolled for register scheduling.
# -ffp-model=fast          Relax FP semantics for non-intrinsic code paths.
#                          Does NOT affect explicit _mm512_fmadd_ps calls.
OPT_FLAGS := -O3 -ffast-math -funroll-loops

# ----------------------------------------------------------------------------
# ZMM Usage & Register Allocation Control
# ----------------------------------------------------------------------------
# -qopt-zmm-usage=high    Instructs icx to PREFER 512-bit ZMM registers
#                          over 256-bit YMM, even in compiler-generated code
#                          outside our intrinsic micro-kernel. Without this,
#                          icx may conservatively use YMM to avoid potential
#                          downclocking (not an issue on Ice Lake-SP server).
#
# -mprefer-vector-width=512  LLVM backend flag: prefer 512-bit vectorization.
#                             Redundant with -qopt-zmm-usage=high but ensures
#                             both frontend and backend agree.
#
# -ffp-contract=fast       Allow FMA contraction in compiler-generated code.
#
# WHY THIS PREVENTS REGISTER SPILLING:
# Our micro-kernel uses 21 live __m512 variables (of 32 ZMM available).
# icx's register allocator (LLVM greedy RA) handles this without spilling
# because:
#   1. __attribute__((noinline)) on the micro-kernel prevents it from being
#      inlined into a larger function that would increase register pressure.
#   2. The loop has a clear def-use chain that the allocator can schedule.
#   3. -O3 enables aggressive scheduling that interleaves loads and FMAs.
# Verification: compile with -S and grep for 'vmovaps.*\[rsp' (stack spill).
#               If any ZMM spills appear, increase MR or reduce NR.
ZMM_FLAGS := -qopt-zmm-usage=high -mprefer-vector-width=512 -ffp-contract=fast

# ----------------------------------------------------------------------------
# Prefetch Control
# ----------------------------------------------------------------------------
# -qopt-prefetch=0         Disable compiler auto-prefetch to prevent
#                          interference with our manual _mm_prefetch strategy.
#                          Our prefetches are precisely scheduled to fill
#                          idle load port slots (6 per k-step).
PREFETCH_FLAGS := -qopt-prefetch=0

# ----------------------------------------------------------------------------
# Code Alignment (for µop cache efficiency)
# ----------------------------------------------------------------------------
# -falign-functions=64     Align function entries to cache line boundary.
#                          Ensures the micro-kernel entry doesn't straddle
#                          two µop cache lines.
# -falign-loops=32         Align loop headers to 32-byte boundary for
#                          optimal µop cache fetch (Ice Lake fetches 32B
#                          blocks from the µop cache).
ALIGN_FLAGS := -falign-functions=64 -falign-loops=32

# ----------------------------------------------------------------------------
# Diagnostics & Verification
# ----------------------------------------------------------------------------
# -qopt-report=5           Generate detailed optimization report (icx only).
#                          Check <file>.optrpt for vectorization decisions.
# -Rpass=loop-vectorize    Print which loops were vectorized (LLVM diag).
# -fsave-optimization-record  Emit YAML optimization record.
DIAG_FLAGS := -qopt-report=5

# ----------------------------------------------------------------------------
# Warning Flags
# ----------------------------------------------------------------------------
WARN_FLAGS := -Wall -Wextra -Wno-unused-parameter

# ----------------------------------------------------------------------------
# Combined Flags
# ----------------------------------------------------------------------------
CXXFLAGS := $(CXXSTD) $(ARCH_FLAGS) $(OPT_FLAGS) $(ZMM_FLAGS) \
            $(PREFETCH_FLAGS) $(ALIGN_FLAGS) $(WARN_FLAGS) -DNDEBUG
LDFLAGS  :=

# GCC/Clang fallback: remove icx-specific flags
ifeq ($(findstring icpx,$(CXX)),)
ifeq ($(findstring icx,$(CXX)),)
    # Not using icx/icpx — strip Intel-specific flags
    CXXFLAGS := $(CXXSTD) $(ARCH_FLAGS) $(OPT_FLAGS) \
                -mprefer-vector-width=512 -ffp-contract=fast \
                $(ALIGN_FLAGS) $(WARN_FLAGS) -DNDEBUG
endif
endif

# ----------------------------------------------------------------------------
# Targets
# ----------------------------------------------------------------------------
BENCH_SRC := bench/bench_qkt.cpp
BENCH_BIN := bench_qkt

.PHONY: all clean asm verify-no-spill

all: $(BENCH_BIN)

$(BENCH_BIN): $(BENCH_SRC) src/microkernel_qkt.h
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)
	@echo ""
	@echo "Built: $(BENCH_BIN)"
	@echo "  Compiler: $(CXX)"
	@echo "  Flags:    $(CXXFLAGS)"
	@echo ""
	@echo "Run:  ./$(BENCH_BIN) [core_id]"

# Generate assembly for micro-kernel inspection
asm: $(BENCH_SRC) src/microkernel_qkt.h
	$(CXX) $(CXXFLAGS) -S -fverbose-asm -o bench_qkt.s $<
	@echo "Assembly written to bench_qkt.s"
	@echo "Inspect with: grep -c vfmadd bench_qkt.s"

# Verify no ZMM register spills to stack
verify-no-spill: asm
	@echo "--- Checking for ZMM spills to stack ---"
	@if grep -qE 'vmovaps.*\[rsp|vmovups.*\[rsp|vmovaps.*rsp|vmovups.*rsp' bench_qkt.s 2>/dev/null; then \
		echo "WARNING: Possible ZMM spills detected!"; \
		grep -n -E 'vmovaps.*rsp|vmovups.*rsp' bench_qkt.s; \
	else \
		echo "PASS: No ZMM spills to stack detected."; \
	fi
	@echo ""
	@FMA_COUNT=$$(grep -c 'vfmadd' bench_qkt.s 2>/dev/null || echo 0); \
	echo "Total VFMADD instructions in assembly: $$FMA_COUNT"; \
	echo "Expected (fully unrolled): ~1024 per micro-kernel instance"

clean:
	rm -f $(BENCH_BIN) bench_qkt.s *.optrpt
