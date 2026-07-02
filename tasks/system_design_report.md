# AccESM: System Design & Experimental Methodology Report

## Architecture-Aware CPU Inference Acceleration for ESM-2 on Ice Lake-SP with AVX-512

> **Target Venue:** ICPP 2026  
> **Target Hardware:** Dual-socket Intel Xeon Silver 4316 (Ice Lake-SP, 3rd Gen Xeon Scalable)  
> **Target Model:** ESM-2 (esm2_t33_650M_UR50D) — Encoder-only Protein Language Model

---

## 0. Quantitative Workload & Hardware Characterization

Before presenting the system innovations, we first establish the quantitative foundation by profiling the hardware capabilities and the per-operator arithmetic intensity of ESM-2. All subsequent design decisions are grounded in this analysis.

### 0.1 ESM-2 t33_650M Architecture Parameters

| Parameter | Value |
|---|---|
| `num_hidden_layers` | 33 |
| `hidden_size` (d_model) | 1280 |
| `num_attention_heads` | 20 |
| `head_dim` (d_k) | 64 |
| `intermediate_size` (d_ff) | 5120 |
| `vocab_size` | 33 |
| `max_position_embeddings` | 1026 |
| `position_embedding_type` | Rotary (RoPE) |
| `hidden_act` | GELU |
| Total Parameters | ~650M (~2.6 GB in FP32) |

### 0.2 Ice Lake-SP (Xeon Silver 4316) Microarchitectural Profile

| Specification | Per Core | Per Socket (20 Cores) | Dual Socket |
|---|---|---|---|
| FMA-512 Execution Ports | 2 (Port 0, Port 1) | 40 | 80 |
| ZMM Registers | 32 | — | — |
| FP32 Ops/Cycle (FMA) | 2 × 16 × 2 = 64 | 1,280 | 2,560 |
| L1D Cache | 48 KB (12-way) | — | — |
| L2 Cache (Unified) | 1.25 MB (20-way) | — | — |
| L3 Cache (Shared, Non-inclusive) | — | 30 MB | 60 MB |
| DDR4-2667 Channels | — | 8 (170.6 GB/s peak) | 16 (341.2 GB/s peak) |
| TDP | — | 150 W | 300 W |

**Peak FP32 Throughput Estimation (Single Socket):**

At estimated all-core AVX-512 sustained frequency of ~1.9 GHz (TDP-limited):

$$\text{Peak}_{\text{FP32}} = 20 \times 2 \times 16 \times 2 \times 1.9 = 2,432 \text{ GFLOPS} \approx 2.43 \text{ TFLOPS}$$

**Peak DRAM Bandwidth (Single Socket, ~80% achievable):**

$$\text{BW}_{\text{DRAM}} = 8 \times 21.33 \approx 170.6 \text{ GB/s (peak)}, \quad \sim136 \text{ GB/s (sustainable)}$$

**Roofline Ridge Point:**

$$\text{Ridge Point} = \frac{2432}{136} \approx 17.9 \text{ FLOPS/Byte}$$

### 0.3 Per-Operator Roofline Classification (N = Sequence Length)

For each operator in a single Transformer layer of ESM-2, we compute the FLOPs, memory traffic, and arithmetic intensity (AI). The classification determines our optimization strategy.

**Linear Projections (QKV, Output, FFN):**

For Y = X·W^T, where X ∈ ℝ^{N×K}, W ∈ ℝ^{O×K}:

$$AI = \frac{2 \cdot N \cdot O \cdot K}{4 \cdot (N \cdot K + O \cdot K + N \cdot O)}$$

| Operator | Dimensions (M×N×K) | FLOPs (N=512) | AI (N=512) | Bound |
|---|---|---|---|---|
| QKV Projection | N×3840×1280 | 5.03 GFLOP | ~142 F/B | **Compute** |
| Output Projection | N×1280×1280 | 1.68 GFLOP | ~142 F/B | **Compute** |
| FFN Up (W1) | N×5120×1280 | 6.71 GFLOP | ~127 F/B | **Compute** |
| FFN Down (W2) | N×1280×5120 | 6.71 GFLOP | ~127 F/B | **Compute** |

**Attention Score & Context:**

| Operator | Dimensions | FLOPs (N=512) | AI | Bound |
|---|---|---|---|---|
| Q·K^T (per head) | N×N×64 | 33.6 MFLOP | ~16 F/B | **Compute** (borderline) |
| Softmax | N×N | — | ~3 F/B | **Memory** |
| Attn·V (per head) | N×64×N | 33.6 MFLOP | ~16 F/B | **Compute** (borderline) |
| All 20 heads | — | 1.34 GFLOP | — | — |

**Element-wise & Normalization:**

| Operator | AI | Bound | Note |
|---|---|---|---|
| LayerNorm | ~5 F/B | **Memory** | 2× per layer (pre-attn, pre-FFN) |
| GELU Activation | ~8 F/B | **Memory** | Transcendental function, hard to vectorize |
| Residual Add | ~0.25 F/B | **Memory** | Pure bandwidth |
| RoPE | ~6 F/B | **Memory** | Trigonometric computation on Q, K |

**Total FLOPs per Forward Pass (33 layers, N=512):**

$$\text{Total} \approx 33 \times (5.03 + 1.34 + 1.68 + 6.71 + 6.71) \approx 708.5 \text{ GFLOP}$$

**Theoretical Lower-Bound Latency (single socket, 100% utilization):**

$$T_{\text{lower}} = \frac{708.5}{2432} \approx 0.29 \text{ s}$$

---

## 1. Core System-Level Innovations ("ICPP Hooks")

### 1.1 Innovation I: CPU-FlashAttention — Cache-Hierarchy-Aware Tiled Attention with Online Softmax

#### Motivation

Standard (materialized) attention computes the full N×N score matrix S = Q·K^T before applying softmax. For a single attention head at N=1024, this matrix occupies 1024² × 4B = 4 MB — already exceeding the per-core L2 capacity (1.25 MB). Across 20 heads, the total attention memory footprint reaches **80 MB**, which cannot reside in the 30 MB shared L3 cache either, forcing repeated DRAM round-trips.

GPU-centric FlashAttention (Dao et al., 2022) solves the analogous problem by keeping attention tiles in GPU SRAM. We propose **CPU-FlashAttention**, an adaptation that replaces the GPU's two-level memory hierarchy (SRAM ↔ HBM) with the CPU's three-level hierarchy (L1D ↔ L2 ↔ L3/DRAM), requiring fundamentally different tile sizing and scheduling strategies.

#### Design

**Tiling Strategy (L2-Resident Tiles):**

We partition the attention computation into blocks: Q is divided into row-blocks of size B_r, and K/V into column-blocks of size B_c. The partial score tile S_ij ∈ ℝ^{B_r × B_c} must fit within the L2 cache alongside the Q, K, V blocks.

L2 budget per core = 1.25 MB. Accounting for Q-block, K-block, V-block, partial output O-block, and softmax statistics:

$$B_r \times 64 \times 4 + B_c \times 64 \times 4 + B_r \times B_c \times 4 + B_r \times 64 \times 4 + B_r \times 8 \leq 1.25 \text{ MB}$$

Solving with B_r = B_c = B:

$$512B + 4B^2 \leq 1,310,720 \implies B \leq 506$$

We choose **B_r = B_c = 256** (conservative, leaves headroom for prefetch buffers and stack), yielding a tile S_ij of size 256 × 256 × 4B = **256 KB**, well within L2.

**Online Softmax (Milakov & Gimelshein, 2018):**

The critical algorithmic component is the online (streaming) softmax that avoids a second pass over the score matrix:

For each Q-block i, iterate over K-blocks j:
1. Compute partial score: S_ij = Q_i · K_j^T / √d_k
2. Track running maximum: m_i^{(j)} = max(m_i^{(j-1)}, rowmax(S_ij))
3. Update scaling factor: α = exp(m_i^{(j-1)} - m_i^{(j)})
4. Rescale running sum: l_i^{(j)} = α · l_i^{(j-1)} + rowsum(exp(S_ij - m_i^{(j)}))
5. Rescale running output: O_i^{(j)} = α · O_i^{(j-1)} + exp(S_ij - m_i^{(j)}) · V_j

**AVX-512 Vectorization of Online Softmax:**

The per-row `exp()` and `max()` reductions map naturally onto ZMM registers:
- `rowmax()`: `_mm512_max_ps` across 16-wide vectors, then horizontal reduction via `_mm512_reduce_max_ps`
- `exp()`: Vectorized via polynomial approximation (Cephes-style) within AVX-512, ~12 instructions for 16 FP32 exp() evaluations
- The rescaling factor α involves a single scalar `exp()` per row per tile — negligible overhead

**Parallelization Across Heads:**

The 20 attention heads are embarrassingly parallel. We assign one head per physical core (20 heads on 20 cores), achieving perfect load balance with zero inter-core synchronization for the attention phase.

#### Novelty Claim

While FlashAttention has been extensively studied for GPU SRAM↔HBM, a rigorous CPU adaptation targeting the L1↔L2↔DRAM hierarchy with AVX-512-specific tile sizing and vectorized online softmax has not been systematically explored. Key differences from GPU FlashAttention:

1. **Three-level vs. two-level hierarchy** → requires hierarchical tiling (L1 for micro-kernel, L2 for attention tile)
2. **Software-managed prefetching** vs. hardware-managed cache → explicit `PREFETCHT0`/`PREFETCHT1` insertion
3. **Head-level parallelism** maps to physical cores (no warp/block abstraction)

---

### 1.2 Innovation II: ESM-2-Specialized Register-Blocked GEMM Micro-Kernels

#### Motivation

Generic BLAS libraries (MKL, OpenBLAS) use dimension-agnostic micro-kernels designed for arbitrary GEMM sizes. However, ESM-2's architecture has a **small set of fixed dimensions** that appear repetitively across all 33 layers:

- head_dim = 64 (all attention GEMMs)
- d_model = 1280 (projection GEMMs)
- d_ff = 5120 (FFN GEMMs)

This regularity enables **compile-time dimension specialization** — micro-kernels where the inner dimension K is a known constant, allowing full loop unrolling, precise register allocation, and elimination of all loop overhead.

#### Design

**Micro-Kernel Architecture for GEMM C += A · B^T (FP32):**

With 32 ZMM registers, we design the optimal register blocking:

- **C accumulator tile:** M_r × N_r, where N_r is a multiple of 16 (ZMM width for FP32)
- **A panel:** Loaded row-by-row into ZMM registers
- **B panel:** Broadcast from memory

For our primary tile M_r = 6, N_r = 32 (2 ZMM registers per row):
- C accumulator: 6 × 2 = **12 ZMM registers**
- B broadcast: **2 ZMM registers** (one for each N_r/16 column-block)
- A broadcast: **1 ZMM register** (broadcast scalar from A row)
- Remaining: **17 ZMM registers** for prefetch targets, intermediate values

The micro-kernel inner loop for K=64 (attention GEMM):

```
for k in 0..63:   // fully unrolled at compile time
    zmm_b0 = load(B[k, 0:16])    // 16 FP32 from B
    zmm_b1 = load(B[k, 16:32])   // next 16 FP32
    for m in 0..5:                // fully unrolled
        zmm_a = broadcast(A[m, k])  // 1x16 broadcast
        zmm_c[m][0] = fmadd(zmm_a, zmm_b0, zmm_c[m][0])
        zmm_c[m][1] = fmadd(zmm_a, zmm_b1, zmm_c[m][1])
```

Total FMA instructions per micro-kernel invocation: 64 × 6 × 2 = **768 FMAs**  
Total FLOPs: 768 × 2 = **1,536 FLOPs**

**Dimension-Specific Optimizations:**

| GEMM Context | K (inner dim) | Specialization |
|---|---|---|
| Q·K^T (per head) | 64 | **Fully unrolled** K-loop; Q row fits in 4 ZMM registers |
| Attn·V (per head) | N (variable) | Tiled K-loop with B_c from CPU-FlashAttention |
| QKV Projection | 1280 | K-loop tiled by 64, exploiting L1 temporal locality |
| FFN Up/Down | 1280 or 5120 | K-loop tiled, with software prefetch for next K-tile |

**Fused RoPE + Q·K^T Micro-Kernel:**

Rotary Position Embeddings (RoPE) apply a rotation to Q and K vectors based on position. Instead of computing RoPE as a separate pass (which doubles memory traffic for Q and K), we fuse RoPE into the Q·K^T micro-kernel:

1. Load Q[pos, 0:63] into 4 ZMM registers
2. Apply in-register rotation: interleave even/odd elements, multiply by sin/cos, add
3. Immediately use the rotated Q for dot product with K (also rotated in-register)

This eliminates one full read+write of Q and K matrices (saving 2 × N × 64 × 4B per head per layer).

#### Novelty Claim

While dimension-specialized GEMM is not new in principle, the combination of (a) compile-time unrolling for ESM-2's fixed head_dim=64, (b) fused RoPE within the attention micro-kernel, and (c) optimal register blocking for the 32-ZMM register file of Ice Lake constitutes a novel, domain-specific micro-kernel design that generic libraries cannot match.

---

### 1.3 Innovation III: Deep Operator Fusion with Cross-Layer Software Prefetch Pipeline

#### Motivation

A standard Transformer layer in ESM-2 consists of 10+ distinct operators executed sequentially. Each operator reads its input from memory and writes its output back. For memory-bound operators (LayerNorm, GELU, Residual Add), this repeated DRAM round-tripping dominates latency. Moreover, between layers, the weight matrices (each up to 26.2 MB for FFN) must be fetched from DRAM into cache, potentially stalling the compute pipeline.

#### Design

**Intra-Layer Fusion (Reducing Memory Round-Trips):**

We identify three fusion opportunities within each Transformer layer:

**Fusion Group 1: Pre-Attention**
```
Input: X (residual stream)
Fused: LayerNorm(X) → QKV_Proj(LN(X)) → Q, K, V
Passes over X: 1 (instead of 2)
```
LayerNorm statistics (mean, variance) are computed in the first pass; the normalized output is immediately consumed by the QKV projection GEMM without materializing the LayerNorm output tensor.

**Fusion Group 2: Post-Attention**
```
Input: Attention output O, Residual X
Fused: ResidualAdd(X, OutProj(O)) → LayerNorm(result)
Passes: 1 (instead of 3: projection, add, norm)
```

**Fusion Group 3: FFN**
```
Input: LayerNorm output
Fused: FFN_Up(input) → GELU(up) → FFN_Down(gelu_out) → ResidualAdd
```
The GELU activation is fused into the FFN_Up GEMM epilogue: each output tile of FFN_Up immediately applies GELU before being written to memory, so the intermediate activation (N × 5120 × 4B = up to 20 MB for N=1024) is **never fully materialized**.

**Vectorized GELU Approximation:**

Standard GELU requires `erf()` which is expensive. We use the tanh-approximation:

$$\text{GELU}(x) \approx 0.5x \left(1 + \tanh\left[\sqrt{2/\pi}(x + 0.044715 x^3)\right]\right)$$

The `tanh()` is implemented via AVX-512 as `tanh(x) = 2·sigmoid(2x) - 1`, where `sigmoid` uses a 4th-order rational polynomial approximation, achieving < 2 ULP error with ~15 AVX-512 instructions for 16 elements.

**Cross-Layer Software Prefetch Pipeline:**

While Layer L's attention phase is executing (compute-bound, ~30% of layer time), the weight matrices for Layer L+1's FFN projection can be prefetched into L3 cache using software prefetch instructions:

```
// During Layer L attention computation:
for (tile in layer_L_attention_tiles):
    compute_attention_tile(tile)       // compute-bound, FMA-saturated
    prefetch_ffn_weights(L+1, tile_id) // PREFETCHT2 → L3 fill
```

The insight: AVX-512 FMA instructions occupy Ports 0 and 1, while `PREFETCHT2` dispatches on Port 2/3 (load ports). These are **non-competing resources**, enabling truly concurrent prefetch and compute.

**Weight Matrix Sizing and Prefetch Scheduling:**

| Weight Matrix | Size (Bytes) | Fits in L3? |
|---|---|---|
| QKV (W_Q, W_K, W_V) | 3 × 1280 × 1280 × 4 = 19.7 MB | Yes (within 30 MB) |
| Output (W_O) | 1280 × 1280 × 4 = 6.55 MB | Yes |
| FFN Up (W_1) | 1280 × 5120 × 4 = 26.2 MB | Tight (87% of L3) |
| FFN Down (W_2) | 5120 × 1280 × 4 = 26.2 MB | Tight (87% of L3) |

FFN weights (52.4 MB combined) exceed L3 capacity. The prefetch pipeline schedules W_1 prefetch during the attention phase, and W_2 prefetch during the FFN_Up GEMM (overlapping W_2 load with W_1 compute).

#### Novelty Claim

The cross-layer software prefetch pipeline exploiting the orthogonality of FMA ports (0/1) and load ports (2/3) is an architecture-specific optimization unique to Ice Lake's port assignment. Combined with deep intra-layer fusion that eliminates materialization of all intermediate activations (including the large FFN intermediate tensor), this constitutes a novel "memory-traffic-minimal" Transformer execution strategy for CPUs.

---

### 1.4 Innovation IV: NUMA-Topology-Aware Execution with Power-Envelope-Conscious SIMD Scheduling

#### Motivation

The dual-socket configuration introduces NUMA effects: cross-socket memory access incurs ~1.7× latency penalty and halved bandwidth. Meanwhile, sustained all-core AVX-512 FMA workloads on a 150W TDP processor will trigger thermal/power-based frequency throttling (distinct from the license-based downclocking that Ice Lake largely eliminated). Naive thread deployment leads to suboptimal utilization.

**Key Insight on Ice Lake AVX-512 Frequency Behavior:**

Unlike Skylake, Ice Lake-SP eliminated the severe license-based AVX-512 frequency penalties. Heavy 512-bit FMA instructions now share the L1 license (same as AVX-256 heavy on Skylake). However, on server SKUs with 20+ cores at 150W TDP, **sustained all-core AVX-512 FMA still causes significant power-limited frequency reduction** to stay within the thermal envelope. Our measurements (to be confirmed empirically) estimate:

| Workload Type | Estimated All-Core Freq (4316) |
|---|---|
| Scalar / SSE | ~2.6 GHz |
| AVX-512 Light (integer, logical) | ~2.4 GHz |
| AVX-512 Heavy (FMA sustained) | ~1.8–2.0 GHz |

The frequency delta is not due to license transitions (as in Skylake) but due to **power budget saturation**: FMA units consume significantly more power than ALU or load/store units.

#### Design

**Part A: NUMA-Aware Memory Placement and Thread Binding**

**Strategy 1 — Single-Socket Execution (recommended for most cases):**

```
numactl --cpunodebind=0 --membind=0 ./accesm_inference
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_NUM_THREADS=20
```

All model weights and activations are allocated on Socket 0's local memory. All 20 physical cores of Socket 0 are used. HyperThreading is **disabled** for AVX-512 workloads because both HT siblings share the same FMA execution units — HT provides zero additional FMA throughput while increasing L1/L2 cache pressure.

**Strategy 2 — Dual-Socket Execution (for large models or long sequences):**

When N > 512 or using ESM-2 3B:

- **Weight replication:** Duplicate model weights on both sockets' local memory. Memory cost: 2 × 2.6 GB = 5.2 GB (feasible with 8-channel DDR4 per socket).
- **Head-level parallelism:** Socket 0 handles heads 0–9, Socket 1 handles heads 10–19. Each socket reads only local weight copies.
- **AllReduce for output projection:** After head-parallel attention, a single cross-socket reduction (1280 FP32 values per token = 5 KB) is needed — negligible bandwidth.

**Part B: Power-Envelope-Aware SIMD Width Scheduling**

Instead of uniformly applying AVX-512 everywhere, we apply an operator-level SIMD width policy based on the roofline analysis from Section 0.3:

| Operator Category | AI vs Ridge | SIMD Strategy | Rationale |
|---|---|---|---|
| GEMM (QKV, FFN, Output) | AI >> 17.9 | **AVX-512 FMA** (full 512-bit) | Compute-bound: 2× SIMD width outweighs ~15% freq loss |
| Attention Q·K^T / Attn·V | AI ≈ 16 | **AVX-512 FMA** | Borderline compute-bound: 512-bit still wins |
| Softmax | AI ≈ 3 | **AVX-256** | Memory-bound: avoid power overhead of 512-bit |
| LayerNorm | AI ≈ 5 | **AVX-256** | Memory-bound: bandwidth is bottleneck, not compute |
| GELU | AI ≈ 8 | **AVX-512** (non-FMA) | Uses light instructions (no FMA penalty) |
| Residual Add | AI ≈ 0.25 | **AVX-256** or **Streaming Store** | Pure bandwidth: use non-temporal stores |

**Quantitative Justification:**

For a memory-bound operator (e.g., LayerNorm, AI = 5 F/B):

$$\text{Throughput}_{\text{512}} = BW \times \frac{f_{\text{heavy}}}{f_{\text{ref}}} \times AI = 136 \times \frac{1.9}{2.3} \times 5 = 561 \text{ GFLOPS}$$

$$\text{Throughput}_{\text{256}} = BW \times \frac{f_{\text{light}}}{f_{\text{ref}}} \times AI = 136 \times \frac{2.3}{2.3} \times 5 = 680 \text{ GFLOPS}$$

Using AVX-256 for memory-bound operators achieves **21% higher effective throughput** due to the higher sustained frequency. Crucially, this also provides a "power cooling window" — the brief AVX-256 periods between FMA-heavy GEMMs allow the core to recover frequency for the next compute burst.

**Part C: Selective VNNI Acceleration (Accuracy-Constrained Mixed Precision)**

While aggressive INT8 PTQ is prohibited for ESM-2 due to downstream regression sensitivity, we propose a **layer-selective, task-validated** mixed-precision strategy that exploits AVX512-VNNI for specific operators:

1. **Sensitivity Profiling:** For each of the 33 layers, measure the cosine similarity between FP32 and INT8 (per-channel symmetric quantization) outputs using a calibration set of 1000 protein sequences.

2. **Selective INT8 via VNNI:** Layers with cosine similarity > 0.9999 between FP32 and INT8 outputs are candidates for VNNI acceleration. The `VPDPBUSD` instruction computes 4 INT8 multiply-accumulates per 32-bit lane — a **4× throughput gain** over FP32 FMA.

3. **Accuracy Firewall:** INT8 is **never** applied to:
   - The first and last 3 layers (known to be precision-sensitive for representation quality)
   - The attention score computation (softmax amplifies quantization noise)
   - Only the FFN linear layers in the "safe" middle layers are INT8 candidates

4. **End-to-End Validation Gate:** The mixed-precision configuration is accepted **only if** the downstream Spearman correlation on the FLIP benchmark degrades by < 0.005 compared to full FP32.

Expected speedup from selective VNNI: If 50% of FFN FLOPs (which constitute ~62% of total FLOPs) can use INT8, the net speedup is ~1.6×.

#### Novelty Claim

The combination of (a) empirically-grounded power-envelope-aware SIMD scheduling (distinct from Skylake-era license-level avoidance), (b) dual-socket weight replication with head-level parallelism, and (c) biologically-validated selective VNNI quantization with a formal accuracy firewall constitutes a comprehensive, system-aware execution strategy that is novel in the context of protein language model inference.

---

## 2. Rigorous Experimental Methodology

### 2.1 Baseline Systems

We propose the following hierarchy of baselines, from weakest to strongest, to demonstrate the optimization gap:

#### Tier 1: Naive CPU Baselines

| Baseline | Configuration | Expected Strength |
|---|---|---|
| **PyTorch Eager (FP32)** | `torch.set_num_threads(40)`, MKL backend, no JIT | Weakest; establishes the "unoptimized" bound |
| **PyTorch + torch.compile** | TorchInductor backend, `mode="max-autotune"` | Moderate; tests compiler auto-optimization |

#### Tier 2: Production CPU Inference Engines

| Baseline | Configuration | Expected Strength |
|---|---|---|
| **IPEX (Intel Extension for PyTorch)** | FP32, JIT trace + graph optimization | Strong; Intel's first-party optimization |
| **IPEX + INT8 PTQ** | Per-channel symmetric INT8 quantization via IPEX | Upper bound on INT8 throughput (sacrifices accuracy) |
| **ONNX Runtime (MLAS EP)** | FP32, exported via `torch.onnx.export`, graph-optimized | Strong; cross-platform optimized |
| **OpenVINO** | FP32 + INT8, auto-tuned for Ice Lake | Very strong; Intel's inference-specific engine |

#### Tier 3: GPU Baselines (for TCO Comparison)

| Baseline | Configuration | Purpose |
|---|---|---|
| **PyTorch on RTX 3060 (12GB)** | FP32 + FP16 (AMP) | Consumer GPU lower bound |
| **PyTorch on RTX 4060 (8GB)** | FP32 + FP16 (AMP) | Consumer GPU upper bound |
| **PyTorch on A100 (40GB)** | FP32 + TF32 + FP16 | Datacenter GPU (TCO reference only) |

**Rationale:** Tier 1 and 2 validate our system optimizations against the strongest existing CPU solutions. Tier 3 validates the paper's core claim: that our optimized CPU inference achieves throughput comparable to consumer GPUs at a fraction of the TCO.

**TCO Model:**

$$\text{TCO}_{\text{3-year}} = \text{Hardware Cost} + 3 \times 365 \times 24 \times \text{Power (kW)} \times \text{Electricity Rate (\$/kWh)}$$

| System | Hardware Cost | TDP | 3-Year TCO (at $0.10/kWh) |
|---|---|---|---|
| Dual Xeon 4316 Server | ~$6,000 | 300W | $6,000 + $7,884 = ~$13,884 |
| Workstation + RTX 3060 | ~$2,000 | 200W (system) | $2,000 + $5,256 = ~$7,256 |
| Workstation + RTX 4060 | ~$2,200 | 200W (system) | $2,200 + $5,256 = ~$7,456 |

The CPU server's higher TCO is justified when: (a) it already exists in the lab (marginal cost = electricity only), (b) it serves multiple workloads simultaneously, and (c) GPU procurement is blocked by budget/supply constraints.

---

### 2.2 Micro-Architectural Profiling with Hardware Performance Counters

We will construct a complete Roofline Model for each operator using Intel VTune Profiler and Linux `perf`. The following metrics are required:

#### 2.2.1 FLOPS Measurement (Numerator of Roofline)

| Event | Counter Name (Ice Lake) | What It Measures |
|---|---|---|
| 512-bit FP32 FMA | `FP_ARITH_INST_RETIRED.512B_PACKED_SINGLE` | Counts retired 512-bit packed single-precision FP ops. Each FMA counts as 2. |
| 256-bit FP32 FMA | `FP_ARITH_INST_RETIRED.256B_PACKED_SINGLE` | Counts retired 256-bit packed single-precision FP ops. |
| Scalar FP32 | `FP_ARITH_INST_RETIRED.SCALAR_SINGLE` | Scalar FP ops (should be near-zero in optimized code). |

**Derived Metric:**

$$\text{Achieved GFLOPS} = \frac{\text{FP\_ARITH}_{\text{512B}} \times 32 + \text{FP\_ARITH}_{\text{256B}} \times 16 + \text{FP\_ARITH}_{\text{scalar}} \times 2}{\text{Wall Time (ns)}}$$

**SIMD Utilization Ratio (key evidence of AVX-512 effectiveness):**

$$\eta_{\text{SIMD}} = \frac{\text{FP\_ARITH}_{\text{512B}} \times 32}{\text{FP\_ARITH}_{\text{512B}} \times 32 + \text{FP\_ARITH}_{\text{256B}} \times 16 + \text{FP\_ARITH}_{\text{scalar}} \times 2}$$

Target: η_SIMD > 0.95 for compute-bound operators (GEMM), demonstrating near-complete 512-bit vectorization.

#### 2.2.2 Memory Traffic Measurement (Denominator of Roofline)

| Level | Hit Event | Miss Event | Derived Metric |
|---|---|---|---|
| L1D | `MEM_LOAD_RETIRED.L1_HIT` | `MEM_LOAD_RETIRED.L1_MISS` | L1 hit rate |
| L2 | `MEM_LOAD_RETIRED.L2_HIT` | `MEM_LOAD_RETIRED.L2_MISS` | L2 hit rate |
| L3/LLC | `MEM_LOAD_RETIRED.L3_HIT` | `MEM_LOAD_RETIRED.L3_MISS` | LLC hit rate |
| DRAM | `UNC_CHA_TOR_INSERTS.IA_MISS` × 64B | — | Total DRAM bytes |

**Key Evidence Targets:**

- **CPU-FlashAttention:** Demonstrate L3 miss rate reduction > 80% compared to materialized attention (the full N×N matrix causes massive L3 thrashing).
- **Register-Blocked GEMM:** Demonstrate L1 hit rate > 95% for the inner loop (B panel fits in L1).
- **Operator Fusion:** Demonstrate DRAM traffic reduction > 40% compared to unfused execution (measured via `UNC_CHA_TOR_INSERTS`).

#### 2.2.3 Frequency & Power Monitoring

| Metric | Method | Purpose |
|---|---|---|
| Per-core Frequency | `CPU_CLK_UNHALTED.THREAD` / `CPU_CLK_UNHALTED.REF_TSC` × f_ref | Validate SIMD width scheduling: memory-bound phases should show higher frequency |
| Per-operator Frequency | VTune Timeline View with per-function markers | Demonstrate the "frequency recovery" effect between FMA bursts |
| Package Power | `RAPL` (Running Average Power Limit) counters | Correlate power consumption with SIMD strategy; show we stay within 150W TDP |
| Energy Efficiency | FLOPS / Joule | Demonstrate that selective AVX-512 achieves better energy efficiency than uniform AVX-512 |

**Compelling Visualization:**

Generate a "Frequency-Time Waterfall" plot showing per-core frequency vs. time across a full forward pass. Annotate operator boundaries. This will visually demonstrate:
1. Frequency dips during sustained FMA (GEMM phases)
2. Frequency recovery during memory-bound phases (LayerNorm, Softmax)
3. The benefit of our mixed-SIMD-width scheduling

#### 2.2.4 NUMA Efficiency Metrics

| Event | Counter | Target |
|---|---|---|
| Local DRAM Access | `MEM_LOAD_L3_MISS_RETIRED.LOCAL_DRAM` | >98% of all DRAM accesses should be local |
| Remote DRAM Access | `MEM_LOAD_L3_MISS_RETIRED.REMOTE_DRAM` | <2% (validates NUMA-aware allocation) |
| UPI Bandwidth | `UNC_UPI_TxL_FLITS.ALL_DATA` | Minimal cross-socket traffic |

---

### 2.3 End-to-End Biological Fidelity Validation

This section is critical: it proves that our system-level optimizations do not compromise the scientific utility of the generated protein representations.

#### 2.3.1 Representation-Level Fidelity Metrics

**Protocol:**
1. Prepare a test set of 500 protein sequences spanning diverse lengths (100–1024 residues) and families (enzymes, structural proteins, membrane proteins).
2. Run inference with both reference PyTorch FP32 and our optimized system.
3. Extract per-token embeddings from the final layer and the mean-pooled sequence embedding.

**Metrics:**

| Metric | Formula | Acceptance Threshold |
|---|---|---|
| Cosine Similarity (per-sequence) | cos(e_ref, e_opt) | > 0.9999 (FP32 path), > 0.999 (mixed-precision) |
| Max Absolute Error | max\|e_ref - e_opt\| | < 1e-3 (FP32), < 1e-2 (mixed-precision) |
| L2 Relative Error | \|\|e_ref - e_opt\|\|_2 / \|\|e_ref\|\|_2 | < 1e-4 (FP32), < 1e-3 (mixed-precision) |
| Per-Layer CKA (Centered Kernel Alignment) | CKA(H_ref^l, H_opt^l) for each layer l | > 0.999 per layer |

#### 2.3.2 Downstream Task Accuracy Validation

**Task 1: Protein Thermostability Prediction (Regression)**

- **Dataset:** FLIP benchmark — Meltome Atlas (thermostability, 28,000 proteins)
- **Method:** Freeze ESM-2, extract embeddings, train a LoRA probe (rank=8) on top
- **Metric:** Spearman ρ between predicted and actual melting temperatures
- **Comparison:** Reference FP32 LoRA vs. Optimized inference LoRA
- **Acceptance:** |Δρ| < 0.005 (no statistically significant degradation)

**Task 2: Enzyme Activity Prediction (Regression)**

- **Dataset:** RuBisCO kinetics dataset (k_cat regression, as motivated in the project context)
- **Method:** Same LoRA probe methodology
- **Metric:** Spearman ρ and MSE
- **Acceptance:** Same threshold

**Task 3: Remote Homology Detection (Classification)**

- **Dataset:** SCOPe superfamily classification (as used in the original ESM paper)
- **Method:** ESM-2 embeddings → linear probe
- **Metric:** Classification accuracy
- **Acceptance:** |ΔAcc| < 0.5%

#### 2.3.3 Statistical Rigor

- 5-fold cross-validation for all downstream tasks
- Report mean ± std for all metrics
- Paired Wilcoxon signed-rank test (non-parametric) between reference and optimized results
- Null hypothesis: "Optimized system produces statistically equivalent downstream performance"
- Significance level: α = 0.05
- The p-value must be > 0.05 (failure to reject H₀) for acceptance

---

### 2.4 Scalability and Sensitivity Studies

#### 2.4.1 Sequence Length Scaling

| Sequence Length | 128 | 256 | 512 | 768 | 1024 |
|---|---|---|---|---|---|
| Measure latency, throughput, cache miss rate, DRAM bandwidth utilization |

Expected behavior: Attention is O(N²), so latency should transition from GEMM-dominated (short sequences) to attention-dominated (long sequences). CPU-FlashAttention's benefit should increase with N.

#### 2.4.2 Model Size Scaling

| Model | Params | Layers | Hidden | Fits in L3? |
|---|---|---|---|---|
| esm2_t12_35M | 35M | 12 | 480 | Yes (weights ~140 MB) |
| esm2_t30_150M | 150M | 30 | 640 | Partially |
| esm2_t33_650M | 650M | 33 | 1280 | No (weights ~2.6 GB) |
| esm2_t36_3B | 3B | 36 | 2560 | No (weights ~12 GB) |

#### 2.4.3 Thread Scaling

Measure strong scaling efficiency from 1 to 20 cores (single socket):

$$\text{Efficiency}(p) = \frac{T_1}{p \times T_p}$$

Plot: Amdahl's law fit with measured serial fraction. Identify the parallelism saturation point.

#### 2.4.4 Ablation Study

Systematically disable each innovation to measure its individual contribution:

| Configuration | Innovations Enabled |
|---|---|
| Baseline (MKL GEMM) | None |
| + CPU-FlashAttention | I only |
| + Specialized Micro-Kernels | I + II |
| + Operator Fusion | I + II + III |
| + NUMA + SIMD Scheduling | I + II + III + IV (full system) |
| + Selective VNNI | Full system + mixed precision |

This ablation table is essential for ICPP reviewers to assess the contribution of each innovation independently.

---

## 3. Expected Results & Paper Narrative

### 3.1 Performance Targets

| Metric | Target |
|---|---|
| End-to-end latency (N=512, t33_650M) | < 500 ms (vs. ~2–4 s PyTorch eager) |
| Speedup over PyTorch Eager | > 5× |
| Speedup over best CPU baseline (IPEX/OpenVINO) | > 1.5× |
| Comparable to RTX 3060 FP32 | Within 2× latency gap |
| FP32 embedding cosine similarity | > 0.9999 |
| Downstream Spearman ρ degradation | < 0.005 |
| SIMD utilization (GEMM operators) | > 95% |
| L3 miss reduction (CPU-FlashAttention) | > 80% |

### 3.2 Paper Story Arc

1. **Problem:** Computational biology labs have CPU clusters but no GPUs. ESM-2 inference is prohibitively slow on CPUs with naive frameworks.
2. **Insight:** ESM-2's encoder-only architecture (pure prefill, fixed dimensions, no KV-cache) is uniquely amenable to CPU-specific optimizations that differ fundamentally from GPU optimizations.
3. **System:** AccESM — a comprehensive, architecture-aware inference system that exploits Ice Lake's AVX-512 capabilities through cache-hierarchy-aware attention, dimension-specialized micro-kernels, deep operator fusion, and NUMA-aware execution.
4. **Results:** 5×+ speedup over PyTorch, 1.5×+ over production CPU engines, approaching consumer GPU performance — all while maintaining full biological fidelity.
5. **Impact:** Democratizes large-scale protein analysis for resource-constrained labs.

---

## 4. Risk Assessment & Mitigation

| Risk | Probability | Impact | Mitigation |
|---|---|---|---|
| AVX-512 thermal throttling worse than expected | Medium | High | Profile early; have AVX-256 fallback path ready |
| MKL/OpenVINO already implements similar optimizations | Medium | High | Focus on ESM-2-specific fusions (RoPE-GEMM, attention tiling) that generic engines cannot do |
| INT8 VNNI causes accuracy degradation | Medium | Medium | Conservative layer selection; accuracy firewall; can drop VNNI and still have 3 strong innovations |
| Reviewer questions novelty over FlashAttention | High | Medium | Emphasize CPU-specific hierarchy (L1/L2/L3 vs SRAM/HBM), explicit prefetch, and the empirical cache analysis |
| Single-sequence (BS=1) throughput claim is niche | Medium | Low | Argue that BS=1 is the realistic scenario for interactive protein engineering workflows |

---

*Report generated for ICPP 2026 submission planning. All quantitative estimates are preliminary and subject to empirical validation on the target hardware.*
