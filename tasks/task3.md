# Phase 3: PoC Implementation with Intel `icx` and Software Prefetching

The mathematical proofs and port pressure analysis are spot on. Your correction regarding the Ice Lake FMA ports (Ports 0/1) is crucial. We will proceed with your exact $M_r=8, N_r=32$ micro-kernel blueprint. 

Since our absolute priority is maximum hardware utilization, we have selected **Intel `icx` (Intel oneAPI DPC++/C++ Compiler)** as our build toolchain. 

Now, please put on your High-Performance Compute Kernel Engineer hat and draft the actual Proof-of-Concept (PoC) C++ intrinsic code and the build system setup. 

### Task 1: The Innermost Loop Intrinsic C++ Code
Write the C++ function for the innermost loop of the $Q \cdot K^T$ micro-kernel (`head_dim = 64`), adhering strictly to your register map.
- Use explicit AVX-512 intrinsics (`_mm512_loadu_ps`, `_mm512_fmadd_ps`, etc.).
- Implement the "Double-Buffered $K^T$ Columns" to hide the L1 latency and eliminate `MOV` instructions.
- **Crucial:** Exploit the 37.5% idle capacity on Load Ports (Ports 2/3) by strategically injecting `_mm_prefetch` instructions to stream the upcoming FFN layer weights into the L2 cache. Show exactly where these prefetch hints are placed relative to the FMA instructions.

### Task 2: Intel `icx` Compiler Flags
Provide the absolute best `icx` compiler flags for this specific Ice Lake target.
- How do we force the compiler to respect our manual register allocation and prevent it from "over-optimizing" or aggressively spilling the 32 ZMM registers?
- Include flags for architecture targeting (e.g., `-xCORE-AVX512`), ZMM usage tuning, and aggressive loop unrolling where applicable.

### Task 3: Precise Cycle Measurement Harness
To validate the 100% FMA port utilization (64 FP32 FLOPS/cycle/core), standard `std::chrono` is insufficient. 
- Provide a lightweight, highly accurate C++ snippet using `__rdtsc()` and memory fences (`_mm_lfence()`) to measure the exact CPU cycles taken by our micro-kernel.
- Briefly explain how to isolate the benchmark to avoid OS context-switch noise (e.g., CPU affinity/pinning).