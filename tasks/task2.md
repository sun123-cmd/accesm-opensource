# Phase 2: Micro-Kernel Architecture & Register Allocation Blueprint

Excellent work on the high-level system design. We will adopt your 4-point framework for our ICPP submission. 

Before we write the actual C++/AVX-512 intrinsic code, we must solidify the foundational engineering of **Idea I (CPU-FlashAttention)** and **Idea II (ESM-2 Dedicated Register-Blocked Micro-kernel)**. Our target remains the Ice Lake-SP (Xeon Silver 4316) CPU, using pure FP32 to guarantee biological fidelity.

Please act as a low-level HPC Kernel Engineer and provide a detailed, quantitative architectural blueprint for the $Q \cdot K^T$ Attention core. 

### Task 1: The L2 Cache Tiling Math
Based on your proposed $256 \times 256$ tiling strategy for Ice Lake's 1.25MB L2 cache:
- Provide the exact memory footprint calculation (in KB) for the $Q_{block}$, $K_{block}$, $V_{block}$, and intermediate $O_{block}$ required for one Tile.
- Prove mathematically that this footprint safely resides within the L2 cache without triggering excessive eviction, accounting for standard L2 cache associativity and other OS overheads.

### Task 2: Strict ZMM Register Mapping (The 32-Register Puzzle)
For the ESM-2 specific $head\_dim = 64$ in FP32, exactly 4 ZMM registers are needed to hold one sequence element's vector.
- Map out the exact allocation of the 32 ZMM registers (`zmm0` to `zmm31`) for the innermost loop of the GEMM micro-kernel.
- How many registers are dedicated to Accumulators (C matrix)? 
- How many are used for broadcasting Q elements, and how many for streaming K elements?
- Show the exact $M_r \times N_r$ register blocking dimensions. 

### Task 3: Instruction-Level Execution Flow (Pseudocode)
Do not write full C++ yet. Instead, provide AVX-512 intrinsic-level pseudocode (using standard Intel naming conventions like `_mm512_load_ps`, `_mm512_fmadd_ps`, `_mm512_set1_ps`) for the innermost unrolled loop.
- Demonstrate how you handle the $head\_dim = 64$ dimension across the 4 ZMM registers.
- Show where memory loads are interleaved with FMA operations to hide latency.

### Task 4: Port Pressure & Bottleneck Prediction
Ice Lake-SP has specific execution ports (Ports 0/5 for FMA, Ports 2/3 for Loads). 
- Based on your innermost loop design, calculate the ratio of Load instructions to FMA instructions.
- Will this specific micro-kernel be Compute-Bound (FMA port saturated) or Memory-Bound (Load port saturated) at the L1/L2 cache level?