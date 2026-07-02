# Phase 6.1: Aggressive Overhead Elimination & Kernel Tuning

Our initial benchmarks reveal a critical issue: at $T=1024$, our speedup is only 1.0x compared to `torch.compile`. The profiling shows that the raw $Q \cdot K^T$ micro-kernel is fast, but we are being completely bottlenecked by system-level overheads:
1. **Dynamic Workspace Allocation:** Allocating memory for intermediate blocks on every `forward()` pass is killing performance for shorter sequences.
2. **K-Matrix Transpose Packing:** Moving K from $(T, head\_dim)$ to our blocked $K^T$ layout in memory before the Attention loop is destroying our L1/L2 cache hit rate and adding massive latency.

We must aggressively eliminate these overheads to beat TorchInductor. Please act as a Low-Level Systems Optimizer and provide the following fixes:

### Task 1: The "Zero-Allocation" Persistent Memory Pool
We cannot call `torch.empty()` or `malloc()` during inference.
- Design a C++ class `AccESMWorkspace` that pre-allocates all necessary pinned memory (for K-packing, intermediate Softmax max/sum arrays, etc.) during model initialization.
- Provide the updated ATen wrapper code showing how this persistent workspace state is passed into our custom operator on every forward pass, reducing dynamic allocation latency to strictly $0$.

### Task 2: In-Register On-the-Fly K Transposition (No Memory Copy)
We must kill the explicit memory transpose. Ice Lake supports advanced AVX-512 shuffle and permutation instructions.
- Design a strategy to load K directly in its native PyTorch layout $(T, head\_dim)$ and transpose it **on-the-fly inside the ZMM registers** using instructions like `_mm512_permutexvar_ps` (VPERMPS) or `_mm512_unpacklo/hi_ps`.
- Update the innermost $Q \cdot K^T$ micro-kernel pseudocode to show how K is loaded, permuted in registers to form our $N_r \times M_r$ block, and immediately fed into the FMA instructions without ever touching memory.

### Task 3: Micro-Benchmark Isolation (Stripping PyTorch)
To know our true theoretical ceiling, we must isolate the C++ kernel from ATen/Python overhead.
- Provide a pure C++ Google Benchmark (or raw RDTSC loop) script that generates dummy FP32 data and measures *only* the execution time of our `fused_attention_forward` function versus a standard MKL SGEMM call. This will tell us if the bottleneck is in PyTorch's dispatcher or our mathematical logic.