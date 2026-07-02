# Micro-Kernel Architecture & Register Allocation Blueprint

## Q·K^T Attention Core — Quantitative Engineering Design for Ice Lake-SP

> **Target CPU:** Intel Xeon Silver 4316 (Ice Lake-SP, Sunny Cove Core)  
> **Target Operation:** S = Q · K^T / √d_k, where Q ∈ ℝ^{N×64}, K ∈ ℝ^{N×64}, S ∈ ℝ^{N×N}  
> **Precision:** Pure FP32 (IEEE 754 single-precision)

---

## Errata: Execution Port Correction

The task description states "Ports 0/5 for FMA, Ports 2/3 for Loads." This requires correction for Ice Lake-SP:

| Port | Function (Ice Lake-SP Server) | Throughput |
|---|---|---|
| **Port 0** | **FMA-512**, FP MUL, FP ADD, AES, Int MUL | 1 uop/cycle |
| **Port 1** | **FMA-512**, FP MUL, FP ADD, Int ALU | 1 uop/cycle |
| Port 2 | **Load AGU** (all widths including 512-bit) | 1 uop/cycle |
| Port 3 | **Load AGU** (all widths including 512-bit) | 1 uop/cycle |
| Port 4, 9 | Store Data | 1 uop/cycle each |
| Port 5 | Vector Shuffle, Int ALU (**NOT** FMA) | 1 uop/cycle |
| Port 6 | Branch, Int ALU | 1 uop/cycle |
| Port 7, 8 | Store Address AGU | 1 uop/cycle each |

**Critical Distinction — Ice Lake Client vs. Server:**

On Ice Lake CLIENT (e.g., i5-1035G4), uops.info measurements confirm that `VFMADD231PS zmm` dispatches exclusively to Port 0 (1 FMA/cycle). However, on **Ice Lake-SP SERVER** (Xeon), both Port 0 and Port 1 have independent, full-width 512-bit FMA units, confirmed by Dr. John McCalpin (Intel) and Microway's architectural documentation:

$$\text{FMA-512 Throughput}_{\text{ICX Server}} = 2 \text{ per cycle (Port 0 + Port 1 independently)}$$

This gives a **per-core peak** of:

$$2 \text{ FMA/cyc} \times 16 \text{ FP32/FMA} \times 2 \text{ ops/FMA} = 64 \text{ FP32 FLOPS/cycle/core}$$

All subsequent analysis uses this **2 FMA/cycle** throughput for Ice Lake-SP.

---

## Task 1: L2 Cache Tiling Math

### 1.1 CPU-FlashAttention Tiling Structure

For a single attention head (head_dim d_k = 64), the full attention computation is:

$$S = \frac{Q \cdot K^T}{\sqrt{d_k}}, \quad P = \text{softmax}(S), \quad O = P \cdot V$$

We tile along the sequence dimension: Q is partitioned into row-blocks of size B_r, K and V into row-blocks of size B_c. For each (Q-block_i, K-block_j) pair, we compute a partial tile S_{ij} ∈ ℝ^{B_r × B_c} and apply online softmax to avoid materializing the full N×N attention matrix.

**Proposed Tile Sizes:** B_r = 256, B_c = 256.

### 1.2 Exact Memory Footprint Calculation

For one tile computation, the following data structures must co-reside in L2 cache:

| Buffer | Shape | Element Size | Footprint | Formula |
|---|---|---|---|---|
| **Q-block** | B_r × d_k = 256 × 64 | 4 B (FP32) | **64.0 KB** | 256 × 64 × 4 = 65,536 B |
| **K-block** (transposed) | d_k × B_c = 64 × 256 | 4 B | **64.0 KB** | 64 × 256 × 4 = 65,536 B |
| **V-block** | B_c × d_k = 256 × 64 | 4 B | **64.0 KB** | 256 × 64 × 4 = 65,536 B |
| **S-tile** (score matrix) | B_r × B_c = 256 × 256 | 4 B | **256.0 KB** | 256 × 256 × 4 = 262,144 B |
| **O-block** (partial output) | B_r × d_k = 256 × 64 | 4 B | **64.0 KB** | 256 × 64 × 4 = 65,536 B |
| **m-vector** (row max) | B_r = 256 | 4 B | **1.0 KB** | 256 × 4 = 1,024 B |
| **l-vector** (row sum) | B_r = 256 | 4 B | **1.0 KB** | 256 × 4 = 1,024 B |
| **Total (Core Buffers)** | — | — | **514.0 KB** | — |

### 1.3 L2 Capacity Verification

**Ice Lake-SP L2 Specification:**
- Capacity: 1.25 MB = 1,280 KB
- Associativity: 20-way set associative
- Cache line: 64 bytes
- Number of sets: 1,280 KB / (64 B × 20) = **1,024 sets**
- Set index bits: bits [15:6] of physical address (10 bits)

**Occupancy Ratio:**

$$\frac{\text{Working Set}}{\text{L2 Capacity}} = \frac{514 \text{ KB}}{1280 \text{ KB}} = 40.2\%$$

This leaves **766 KB (59.8%)** as headroom for:

| Additional Overhead | Estimated Size |
|---|---|
| Double-buffer for next K/V block (prefetch pipeline) | 128 KB |
| Stack, function call frames | 16 KB |
| OS/interrupt handler code+data in L2 | ~64 KB |
| Hardware prefetcher stream buffers | ~32 KB |
| **Total overhead** | **~240 KB** |

**Total with overhead:** 514 + 240 = **754 KB / 1,280 KB = 58.9%**. Safe margin of **41.1%**.

### 1.4 L2 Associativity Conflict Analysis

The risk of cache thrashing depends on how our buffers map to L2 sets. With 1,024 sets and 64-byte cache lines, the set index repeats every:

$$\text{Set Stride} = 1024 \times 64 = 65,536 \text{ B} = 64 \text{ KB}$$

Each of our 64 KB buffers (Q, K^T, V, O) maps to **exactly** 1,024 cache lines spanning all 1,024 sets — occupying **1 way per set** per buffer.

| Buffer | Size | Ways/Set | Notes |
|---|---|---|---|
| Q-block | 64 KB | 1 | 1,024 lines, 1 per set |
| K^T-block | 64 KB | 1 | Same mapping pattern if aligned |
| V-block | 64 KB | 1 | Same mapping pattern |
| O-block | 64 KB | 1 | Same mapping pattern |
| S-tile | 256 KB | 4 | 4,096 lines, 4 per set |
| m + l | 2 KB | <1 | 32 lines, negligible |
| **Total per set** | — | **≤ 8** | Out of 20 ways available |

**Worst-case occupancy: 8 ways per set out of 20 available ways.**

Conflict evictions occur only when more than 20 distinct cache lines map to the same set. Our maximum of 8 ways per set guarantees **zero conflict misses**. The 20-way associativity of Ice Lake's L2 is more than sufficient.

**Alignment Mitigation:** To prevent degenerate aliasing when all buffers start at 64 KB-aligned addresses (causing them to compete for the exact same sets), we apply a **1-cache-line (64 B) offset** between consecutive buffer allocations:

```
Q_block  = base + 0
KT_block = base + 64KB + 64      // +1 cache line offset
V_block  = base + 128KB + 128    // +2 cache lines offset
S_tile   = base + 192KB + 192    // +3 cache lines offset
O_block  = base + 448KB + 256    // +4 cache lines offset
```

This distributes the buffers across different sets, further reducing any potential aliasing.

### 1.5 QED — The 256 × 256 Tile is L2-Safe

$$\text{Working Set (with overhead)} = 754 \text{ KB} < 1280 \text{ KB (L2 Capacity)} \quad \checkmark$$
$$\text{Max Ways/Set} = 8 < 20 \text{ (L2 Associativity)} \quad \checkmark$$
$$\text{Headroom} = 41.1\% \text{ of L2 remains free} \quad \checkmark$$

---

## Task 2: Strict ZMM Register Mapping (The 32-Register Puzzle)

### 2.1 Micro-Kernel Dimensions: M_r × N_r Selection

The micro-kernel computes a tile of S:

$$S_{\text{tile}}[M_r \times N_r] \mathrel{+}= Q_{\text{tile}}[M_r \times 64] \times K^T_{\text{tile}}[64 \times N_r]$$

using the **outer-product formulation** (loop over k = 0..63):

$$\forall k: \quad S_{\text{tile}} \mathrel{+}= Q_{\text{tile}}[:, k] \otimes K^T_{\text{tile}}[k, :]$$

**Register Budget Constraints:**

| Component | Registers Needed | Formula |
|---|---|---|
| S accumulator (C-tile) | M_r × ⌈N_r / 16⌉ | Each ZMM holds 16 FP32 |
| K^T column vector | ⌈N_r / 16⌉ | Loaded once per k-step, shared by all M_r rows |
| Q broadcast scalar | 1 | Reused for each row; `VBROADCASTSS` from memory |
| **Subtotal (active)** | M_r × ⌈N_r / 16⌉ + ⌈N_r / 16⌉ + 1 | |
| Spare (prefetch, pipeline) | 32 - subtotal | Needed for software pipelining |

**Candidate Configurations:**

| M_r × N_r | Accum | K regs | Q reg | Total Active | Spare | B_r/M_r | B_c/N_r | FMA/k | Load/k |
|---|---|---|---|---|---|---|---|---|---|
| 6 × 32 | 12 | 2 | 1 | 15 | 17 | 42.67 ✗ | 8 ✓ | 12 | 8 |
| **8 × 32** | **16** | **2** | **1** | **19** | **13** | **32 ✓** | **8 ✓** | **16** | **10** |
| 12 × 32 | 24 | 2 | 1 | 27 | 5 | 21.33 ✗ | 8 ✓ | 24 | 14 |
| 8 × 48 | 24 | 3 | 1 | 28 | 4 | 32 ✓ | 5.33 ✗ | 24 | 11 |
| 8 × 16 | 8 | 1 | 1 | 10 | 22 | 32 ✓ | 16 ✓ | 8 | 9 |

**Selected: M_r = 8, N_r = 32**

Rationale:
1. **Clean division:** B_r = 256 / M_r = 32 iterations (no tail); B_c = 256 / N_r = 8 iterations (no tail)
2. **19 active registers**, leaving **13 spare** — ample room for double-buffered K loads and software prefetch
3. **16 FMAs per k-step** → requires 8 cycles at 2 FMA/cycle → **exactly saturates both FMA ports**
4. **10 loads per k-step** → requires 5 cycles at 2 loads/cycle → 62.5% load port utilization (not a bottleneck)

### 2.2 Complete ZMM Register Map (zmm0 – zmm31)

```
╔══════════════════════════════════════════════════════════════════╗
║                 ZMM REGISTER ALLOCATION MAP                     ║
║         Micro-Kernel: S[8×32] += Q[8×64] × KT[64×32]          ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  ┌─── ACCUMULATOR REGISTERS (S-tile, 16 ZMM) ───────────────┐  ║
║  │                                                            │  ║
║  │  Row 0: zmm0  = S[0, 0:15]    zmm1  = S[0, 16:31]       │  ║
║  │  Row 1: zmm2  = S[1, 0:15]    zmm3  = S[1, 16:31]       │  ║
║  │  Row 2: zmm4  = S[2, 0:15]    zmm5  = S[2, 16:31]       │  ║
║  │  Row 3: zmm6  = S[3, 0:15]    zmm7  = S[3, 16:31]       │  ║
║  │  Row 4: zmm8  = S[4, 0:15]    zmm9  = S[4, 16:31]       │  ║
║  │  Row 5: zmm10 = S[5, 0:15]    zmm11 = S[5, 16:31]       │  ║
║  │  Row 6: zmm12 = S[6, 0:15]    zmm13 = S[6, 16:31]       │  ║
║  │  Row 7: zmm14 = S[7, 0:15]    zmm15 = S[7, 16:31]       │  ║
║  │                                                            │  ║
║  └─── 16 registers × 16 FP32 = 256 accumulator elements ────┘  ║
║                                                                  ║
║  ┌─── K^T COLUMN REGISTERS (current, 2 ZMM) ────────────────┐  ║
║  │                                                            │  ║
║  │  zmm16 = KT[k, 0:15]   (first 16 columns of K^T row k)  │  ║
║  │  zmm17 = KT[k, 16:31]  (next 16 columns of K^T row k)   │  ║
║  │                                                            │  ║
║  └─── Loaded once per k-step, reused across all 8 Q rows ───┘  ║
║                                                                  ║
║  ┌─── K^T COLUMN REGISTERS (next, 2 ZMM, double-buffer) ────┐  ║
║  │                                                            │  ║
║  │  zmm18 = KT[k+1, 0:15]  (prefetched during current k)   │  ║
║  │  zmm19 = KT[k+1, 16:31] (prefetched during current k)   │  ║
║  │                                                            │  ║
║  └─── Enables software-pipelined K loading ──────────────────┘  ║
║                                                                  ║
║  ┌─── Q BROADCAST REGISTER (1 ZMM, reused per row) ─────────┐  ║
║  │                                                            │  ║
║  │  zmm20 = broadcast(Q[row_i, k])                           │  ║
║  │          Overwritten 8 times per k-step (once per row)    │  ║
║  │          Via VBROADCASTSS from memory (Port 2 or 3)       │  ║
║  │                                                            │  ║
║  └─── 1 register, load-broadcast fusion ─────────────────────┘  ║
║                                                                  ║
║  ┌─── SPARE REGISTERS (10 ZMM) ─────────────────────────────┐  ║
║  │                                                            │  ║
║  │  zmm21 = scaling factor (1/√d_k) broadcast               │  ║
║  │  zmm22 = online softmax: row_max (m_i) accumulator       │  ║
║  │  zmm23 = online softmax: row_sum (l_i) accumulator       │  ║
║  │  zmm24 = online softmax: exp() intermediate              │  ║
║  │  zmm25–zmm28 = reserved for Attn·V epilogue / RoPE       │  ║
║  │  zmm29–zmm31 = prefetch targets for next Q-tile row      │  ║
║  │                                                            │  ║
║  └─── Available for softmax fusion and pipeline ─────────────┘  ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
```

### 2.3 Register Allocation Summary

| Category | Registers | IDs | Count |
|---|---|---|---|
| **Accumulators (C-tile)** | S[8 rows × 2 cols] | zmm0 – zmm15 | **16** |
| **K^T current column** | 32 FP32 loaded | zmm16 – zmm17 | **2** |
| **K^T next column** (double-buffer) | 32 FP32 prefetched | zmm18 – zmm19 | **2** |
| **Q broadcast** | 1 scalar → 16-wide | zmm20 | **1** |
| **Scaling / Softmax / Pipeline** | Various | zmm21 – zmm31 | **11** |
| **Total** | | zmm0 – zmm31 | **32** |

---

## Task 3: Instruction-Level Execution Flow (AVX-512 Intrinsic Pseudocode)

### 3.1 Data Layout Preconditions

Before entering the micro-kernel, data must be **packed** for optimal access patterns:

- **Q-tile** (M_r × d_k = 8 × 64): Row-major. `Q[i][k]` at address `Q_ptr + i * 64 * 4 + k * 4`.
  Each `Q[i][k]` is a single FP32 scalar, consumed via `VBROADCASTSS`.

- **K^T-tile** (d_k × N_r = 64 × 32): Row-major. `KT[k][j]` at address `KT_ptr + k * 32 * 4 + j * 4`.
  Each row `KT[k][0:31]` is 32 contiguous FP32 = 128 bytes = 2 cache lines, loaded as 2 ZMM vectors.

- **S-tile** (M_r × N_r = 8 × 32): Row-major output. Accumulated in ZMM registers, stored at the end.

**Pre-scaling:** Q is pre-multiplied by `1/√d_k = 1/8 = 0.125` before tiling, eliminating the scaling from the inner loop entirely. Zero additional cost.

### 3.2 Inner Loop Pseudocode (Double-Buffered, Fully Unrolled k-Dimension)

```c
// ========================================================================
// MICRO-KERNEL: S_tile[8×32] += Q_tile[8×64] × KT_tile[64×32]
//
// Convention: Q is pre-scaled by 1/√d_k.
// KT_tile is pre-packed into row-major (64 × 32) layout.
// Accumulator in zmm0–zmm15, initialized to zero before first call.
// ========================================================================

// --- Initialization: zero accumulators ---
zmm0  = _mm512_setzero_ps();   // S[0, 0:15]
zmm1  = _mm512_setzero_ps();   // S[0, 16:31]
zmm2  = _mm512_setzero_ps();   // S[1, 0:15]
zmm3  = _mm512_setzero_ps();   // S[1, 16:31]
zmm4  = _mm512_setzero_ps();   // S[2, 0:15]
zmm5  = _mm512_setzero_ps();   // S[2, 16:31]
zmm6  = _mm512_setzero_ps();   // S[3, 0:15]
zmm7  = _mm512_setzero_ps();   // S[3, 16:31]
zmm8  = _mm512_setzero_ps();   // S[4, 0:15]
zmm9  = _mm512_setzero_ps();   // S[4, 16:31]
zmm10 = _mm512_setzero_ps();   // S[5, 0:15]
zmm11 = _mm512_setzero_ps();   // S[5, 16:31]
zmm12 = _mm512_setzero_ps();   // S[6, 0:15]
zmm13 = _mm512_setzero_ps();   // S[6, 16:31]
zmm14 = _mm512_setzero_ps();   // S[7, 0:15]
zmm15 = _mm512_setzero_ps();   // S[7, 16:31]

// --- Pre-load first K^T column (k=0) into the "next" buffer ---
zmm18 = _mm512_load_ps(KT_ptr + 0 * 128);         // KT[0, 0:15]    Port 2
zmm19 = _mm512_load_ps(KT_ptr + 0 * 128 + 64);    // KT[0, 16:31]   Port 3

// ========================================================================
// MAIN LOOP: k = 0 to 63 (fully unrolled by compiler, shown as loop here)
//
// Double-buffer strategy: "current" K^T in zmm16/17, "next" in zmm18/19.
// On EVEN k: compute with zmm16/17, load next into zmm18/19.
// On ODD  k: compute with zmm18/19, load next into zmm16/17.
// This eliminates register-to-register MOV instructions entirely.
// ========================================================================

for (int k = 0; k < 64; k += 2) {

    // ================================================================
    // k_even: Compute using zmm18/zmm19 (loaded in previous iteration)
    //         Load next K^T column (k+1) into zmm16/zmm17
    // ================================================================

    // --- Swap: current = zmm18/19 (pre-loaded), load next into zmm16/17 ---
    // INTERLEAVED: K^T loads for k+1 are issued between FMA pairs
    // to overlap load latency (5 cycles from L1) with FMA execution

    // Row 0: broadcast Q[0, k_even], issue 2 FMAs
    zmm20 = _mm512_set1_ps(Q_ptr[0 * 64 + k]);            // VBROADCASTSS  Port 2/3
    zmm0  = _mm512_fmadd_ps(zmm20, zmm18, zmm0);          // FMA           Port 0
    zmm1  = _mm512_fmadd_ps(zmm20, zmm19, zmm1);          // FMA           Port 1

    // >>> Interleaved K^T prefetch: load KT[k+1] into zmm16/17 <<<
    zmm16 = _mm512_load_ps(KT_ptr + (k + 1) * 128);       // VMOVAPS 512   Port 2
    zmm17 = _mm512_load_ps(KT_ptr + (k + 1) * 128 + 64);  // VMOVAPS 512   Port 3

    // Row 1
    zmm20 = _mm512_set1_ps(Q_ptr[1 * 64 + k]);            // VBROADCASTSS  Port 2/3
    zmm2  = _mm512_fmadd_ps(zmm20, zmm18, zmm2);          // FMA           Port 0
    zmm3  = _mm512_fmadd_ps(zmm20, zmm19, zmm3);          // FMA           Port 1

    // Row 2
    zmm20 = _mm512_set1_ps(Q_ptr[2 * 64 + k]);            // VBROADCASTSS  Port 2/3
    zmm4  = _mm512_fmadd_ps(zmm20, zmm18, zmm4);          // FMA           Port 0
    zmm5  = _mm512_fmadd_ps(zmm20, zmm19, zmm5);          // FMA           Port 1

    // Row 3
    zmm20 = _mm512_set1_ps(Q_ptr[3 * 64 + k]);            // VBROADCASTSS  Port 2/3
    zmm6  = _mm512_fmadd_ps(zmm20, zmm18, zmm6);          // FMA           Port 0
    zmm7  = _mm512_fmadd_ps(zmm20, zmm19, zmm7);          // FMA           Port 1

    // Row 4
    zmm20 = _mm512_set1_ps(Q_ptr[4 * 64 + k]);            // VBROADCASTSS  Port 2/3
    zmm8  = _mm512_fmadd_ps(zmm20, zmm18, zmm8);          // FMA           Port 0
    zmm9  = _mm512_fmadd_ps(zmm20, zmm19, zmm9);          // FMA           Port 1

    // Row 5
    zmm20 = _mm512_set1_ps(Q_ptr[5 * 64 + k]);            // VBROADCASTSS  Port 2/3
    zmm10 = _mm512_fmadd_ps(zmm20, zmm18, zmm10);         // FMA           Port 0
    zmm11 = _mm512_fmadd_ps(zmm20, zmm19, zmm11);         // FMA           Port 1

    // Row 6
    zmm20 = _mm512_set1_ps(Q_ptr[6 * 64 + k]);            // VBROADCASTSS  Port 2/3
    zmm12 = _mm512_fmadd_ps(zmm20, zmm18, zmm12);         // FMA           Port 0
    zmm13 = _mm512_fmadd_ps(zmm20, zmm19, zmm13);         // FMA           Port 1

    // Row 7
    zmm20 = _mm512_set1_ps(Q_ptr[7 * 64 + k]);            // VBROADCASTSS  Port 2/3
    zmm14 = _mm512_fmadd_ps(zmm20, zmm18, zmm14);         // FMA           Port 0
    zmm15 = _mm512_fmadd_ps(zmm20, zmm19, zmm15);         // FMA           Port 1

    // ================================================================
    // k_odd (= k+1): Compute using zmm16/zmm17 (just loaded above)
    //                 Load next K^T column (k+2) into zmm18/zmm19
    // ================================================================

    // Row 0
    zmm20 = _mm512_set1_ps(Q_ptr[0 * 64 + k + 1]);        // VBROADCASTSS  Port 2/3
    zmm0  = _mm512_fmadd_ps(zmm20, zmm16, zmm0);          // FMA           Port 0
    zmm1  = _mm512_fmadd_ps(zmm20, zmm17, zmm1);          // FMA           Port 1

    // >>> Interleaved K^T prefetch: load KT[k+2] into zmm18/19 <<<
    if (k + 2 < 64) {
        zmm18 = _mm512_load_ps(KT_ptr + (k + 2) * 128);       // VMOVAPS   Port 2
        zmm19 = _mm512_load_ps(KT_ptr + (k + 2) * 128 + 64);  // VMOVAPS   Port 3
    }

    // Row 1
    zmm20 = _mm512_set1_ps(Q_ptr[1 * 64 + k + 1]);        // VBROADCASTSS  Port 2/3
    zmm2  = _mm512_fmadd_ps(zmm20, zmm16, zmm2);          // FMA           Port 0
    zmm3  = _mm512_fmadd_ps(zmm20, zmm17, zmm3);          // FMA           Port 1

    // Row 2
    zmm20 = _mm512_set1_ps(Q_ptr[2 * 64 + k + 1]);
    zmm4  = _mm512_fmadd_ps(zmm20, zmm16, zmm4);
    zmm5  = _mm512_fmadd_ps(zmm20, zmm17, zmm5);

    // Row 3
    zmm20 = _mm512_set1_ps(Q_ptr[3 * 64 + k + 1]);
    zmm6  = _mm512_fmadd_ps(zmm20, zmm16, zmm6);
    zmm7  = _mm512_fmadd_ps(zmm20, zmm17, zmm7);

    // Row 4
    zmm20 = _mm512_set1_ps(Q_ptr[4 * 64 + k + 1]);
    zmm8  = _mm512_fmadd_ps(zmm20, zmm16, zmm8);
    zmm9  = _mm512_fmadd_ps(zmm20, zmm17, zmm9);

    // Row 5
    zmm20 = _mm512_set1_ps(Q_ptr[5 * 64 + k + 1]);
    zmm10 = _mm512_fmadd_ps(zmm20, zmm16, zmm10);
    zmm11 = _mm512_fmadd_ps(zmm20, zmm17, zmm11);

    // Row 6
    zmm20 = _mm512_set1_ps(Q_ptr[6 * 64 + k + 1]);
    zmm12 = _mm512_fmadd_ps(zmm20, zmm16, zmm12);
    zmm13 = _mm512_fmadd_ps(zmm20, zmm17, zmm13);

    // Row 7
    zmm20 = _mm512_set1_ps(Q_ptr[7 * 64 + k + 1]);
    zmm14 = _mm512_fmadd_ps(zmm20, zmm16, zmm14);
    zmm15 = _mm512_fmadd_ps(zmm20, zmm17, zmm15);

} // end k-loop (32 iterations of step-2 = 64 k-values)

// --- Store S-tile results back to memory ---
_mm512_store_ps(S_ptr + 0 * 128,       zmm0);
_mm512_store_ps(S_ptr + 0 * 128 + 64,  zmm1);
_mm512_store_ps(S_ptr + 1 * 128,       zmm2);
_mm512_store_ps(S_ptr + 1 * 128 + 64,  zmm3);
// ... (rows 2–6 similarly) ...
_mm512_store_ps(S_ptr + 7 * 128,       zmm14);
_mm512_store_ps(S_ptr + 7 * 128 + 64,  zmm15);
```

### 3.3 Key Design Decisions Explained

**Double-Buffering of K^T Columns (zmm16/17 ↔ zmm18/19):**

The alternating-register strategy eliminates all `VMOVAPS zmm, zmm` (register-to-register move) instructions. On Ice Lake-SP, 512-bit register moves are NOT zero-latency (unlike GP registers), consuming a Port 0 or Port 5 μop. By using even/odd alternation, we save 1 μop per k-step = 64 μops total.

**Interleaving K^T Loads after Row 0:**

The 2 K^T loads for the next k-value (`zmm16/17` or `zmm18/19`) are issued immediately after Row 0's FMAs. This gives them 7 rows × 2 FMAs = 14 FMA cycles ≈ 7 clock cycles to complete their 5-cycle L1 load latency before being needed. By the time the loop wraps to the next k-step, the K^T data is guaranteed to be in-register.

**VBROADCASTSS from Memory (Not Register):**

We use `_mm512_set1_ps(Q_ptr[...])` which compiles to `VBROADCASTSS zmm20, [mem]` — a **single fused μop** on Port 2 or 3. This is cheaper than a separate `VMOVSS` + `VBROADCASTSS zmm, zmm` (2 μops).

### 3.4 L1 Cache Residency of Micro-Kernel Working Set

| Data | Size | Access Pattern | L1 Residency |
|---|---|---|---|
| KT-tile (64 × 32) | 8 KB | Sequential rows, each row accessed once | **Streaming through L1**; each row (128 B = 2 cache lines) evicts naturally |
| Q-tile (8 × 64) | 2 KB | 8 scalar broadcasts per k-step, each from sequential addresses | **Fully resident** in L1 (2 KB << 48 KB L1D) |
| S-tile (8 × 32) | 1 KB | Accumulators in registers, stored at the end | **In registers** (not in cache) |
| **Total L1 footprint** | **~10 KB** | | **Well within 48 KB L1D** |

---

## Task 4: Port Pressure & Bottleneck Prediction

### 4.1 Instruction Count per k-Step (Single k-Value)

For each of the 64 k-values, the micro-kernel executes:

| Instruction | μop Count | Port(s) | Category |
|---|---|---|---|
| `VFMADD231PS zmm, zmm, zmm` | 16 | Port 0 or Port 1 | FMA (compute) |
| `VBROADCASTSS zmm, [mem]` | 8 | Port 2 or Port 3 | Load (Q broadcast) |
| `VMOVAPS zmm, [mem]` | 2 | Port 2 or Port 3 | Load (K^T column) |
| **Total** | **26 μops** | | |

### 4.2 Per-Port Pressure Analysis (per k-step)

| Port | μops Dispatched | Cycles Needed (throughput 1/cycle) | Utilization |
|---|---|---|---|
| **Port 0 (FMA)** | 8 (half of 16 FMAs) | **8 cycles** | **100%** |
| **Port 1 (FMA)** | 8 (half of 16 FMAs) | **8 cycles** | **100%** |
| **Port 2 (Load)** | 5 (half of 10 loads) | **5 cycles** | **62.5%** |
| **Port 3 (Load)** | 5 (half of 10 loads) | **5 cycles** | **62.5%** |
| Port 5 (Shuffle) | 0 | 0 | 0% |
| Port 6 (Branch) | ~0 (unrolled) | ~0 | ~0% |
| Port 4,9 (Store) | 0 (stores at epilogue only) | 0 | 0% |

### 4.3 Bottleneck Determination

$$\text{Cycles per k-step} = \max\left(\frac{\text{FMA μops}}{\text{FMA ports}}, \frac{\text{Load μops}}{\text{Load ports}}\right) = \max\left(\frac{16}{2}, \frac{10}{2}\right) = \max(8, 5) = 8 \text{ cycles}$$

**The micro-kernel is FMA-port-bound (compute-bound).** Both FMA ports are 100% saturated. Load ports have 37.5% idle capacity.

### 4.4 FMA Dependency Chain Analysis

FMA latency on Ice Lake-SP: **4 cycles**. Each accumulator register (e.g., `zmm0`) is written once per k-step (at Row 0). The next write to `zmm0` occurs at the next k-step (8 cycles later for step-by-2, or effectively 8 cycles apart).

$$\text{Inter-update gap for any accumulator} = 8 \text{ cycles (per k-step)} > 4 \text{ cycles (FMA latency)}$$

**No dependency stall.** The 8-cycle gap between successive writes to the same accumulator exceeds the 4-cycle FMA latency by 2×. The out-of-order engine (352-entry ROB on Sunny Cove) has no trouble scheduling these.

For **intra-step** independence: within a single k-step, all 16 FMAs write to **distinct** accumulator registers (zmm0–zmm15), so there are **zero RAW dependencies** within a k-step. The FMA pipe can dispatch 2 FMAs every cycle without any stall.

### 4.5 Steady-State Throughput Calculation

| Metric | Value | Derivation |
|---|---|---|
| FMAs per k-step | 16 | 8 rows × 2 FMAs/row |
| FLOPs per k-step | 512 | 16 FMA × 16 FP32/FMA × 2 ops/FMA |
| Cycles per k-step | 8 | 16 FMA / 2 ports |
| FLOPs per cycle | **64** | 512 / 8 |
| **% of Peak** | **100%** | 64 / 64 (peak = 2 FMA × 16 × 2) |

### 4.6 Full Micro-Kernel Execution Time

| Metric | Value |
|---|---|
| Total k-steps | 64 |
| Total cycles | 64 × 8 = **512 cycles** |
| Total FMAs | 64 × 16 = **1,024 FMA instructions** |
| Total FLOPs | 1,024 × 32 = **32,768 FLOPs** |
| Cross-check | 8 × 32 × 64 × 2 = 32,768 ✓ |
| Time at 1.9 GHz | 512 / 1.9 × 10⁹ = **269.5 ns** |
| Throughput per core | 32,768 / 269.5 ns = **121.6 GFLOPS** |

### 4.7 Full Attention Tile Timing (B_r=256, B_c=256, One Head)

| Level | Iterations | Total Micro-Kernel Calls |
|---|---|---|
| ii-loop (Q rows) | B_r / M_r = 256/8 = 32 | |
| jj-loop (K cols) | B_c / N_r = 256/32 = 8 | |
| **Total** | 32 × 8 = **256 calls** | per (Q-block, K-block) pair |

| Metric | Value |
|---|---|
| Micro-kernel cycles per call | 512 |
| Total cycles per tile | 256 × 512 = **131,072 cycles** |
| Total FLOPs per tile | 256 × 32,768 = **8,388,608 FLOPs** |
| Cross-check | 256 × 256 × 64 × 2 = 8,388,608 ✓ |
| Time per tile at 1.9 GHz | 131,072 / 1.9e9 = **69.0 μs** |

For a full attention pass on a single head (N=512):
- Tiles: (N/B_r) × (N/B_c) = 2 × 2 = 4 tiles per head
- Time: 4 × 69.0 μs = **276 μs per head**
- With 20 heads on 20 cores (embarrassingly parallel): **276 μs total for Q·K^T**

---

## Summary: Key Numbers at a Glance

| Parameter | Value |
|---|---|
| Micro-kernel tile | **M_r = 8 × N_r = 32** |
| ZMM accumulators | **16** (zmm0–zmm15) |
| ZMM K^T (double-buffered) | **4** (zmm16–zmm19) |
| ZMM Q broadcast | **1** (zmm20) |
| ZMM spare | **11** (zmm21–zmm31) |
| Bottleneck | **FMA-port-bound (Port 0 + Port 1, 100%)** |
| Load port utilization | **62.5%** (headroom for prefetch) |
| Achieved FLOPS/cycle | **64 (100% of peak)** |
| L2 tile working set | **514 KB (40% of 1.25 MB L2)** |
| L1 micro-kernel footprint | **~10 KB (21% of 48 KB L1D)** |
| FMA dependency stall | **None** (8-cycle gap > 4-cycle latency) |
