# Phase 5: PyTorch C++ Extension Integration & ATen Operator Wrapping

Our core AVX-512 micro-kernels and NUMA scheduling strategies are finalized. We have decided to integrate these kernels back into the PyTorch ecosystem as Custom C++ Operators via ATen and `pybind11`. 
The goal is a "Zero-Intrusive Drop-in Replacement" for computational biologists using Hugging Face's `transformers` library, allowing them to benefit from our Ice Lake-SP optimizations without leaving Python.

Please act as an expert PyTorch Systems Engineer and draft the integration bridge.

### Task 1: The ATen C++ Wrapper (`src/torch_bind.cpp`)
Write the PyTorch C++ binding function that wraps our $Q \cdot K^T$ and $S \cdot V$ micro-kernels.
- Signature: `torch::Tensor fused_attention_forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V)`
- **Crucial Memory Safety:** Show how you validate that the input tensors are exactly contiguous (`.is_contiguous()`) in memory before extracting raw pointers (`.data_ptr<float>()`).
- **Alignment Handling:** Since PyTorch tensors are not guaranteed to be 64-byte aligned, explain whether we should fallback to `_mm512_loadu_ps` in our kernel, or how we handle the alignment constraint safely without heavy copying overhead.

### Task 2: Bridging OpenMP and PyTorch Threading
PyTorch has its own thread pool. We must enforce our strict "Independent Socket / NUMA-Pinned" strategy from Phase 4.
- How do we inject our `numactl`-like CPU affinity rules (pinning to cores 0-19 or 20-39) dynamically inside the ATen operator, overriding PyTorch's default thread dispatcher?
- Show how to integrate standard OpenMP `#pragma omp parallel for` seamlessly within the ATen wrapper without triggering thread oversubscription.

### Task 3: Python "Monkey-Patching" API
Provide a small Python snippet showing how a biologist would actually use our compiled `.so` library.
- Show how to elegantly "monkey-patch" or replace the standard `ESM2` attention mechanism (e.g., overriding `forward()` in the `transformers` ESM model) with our custom `torch.ops.acc_esm.fused_attention`.
- Emphasize the simplicity: it should require minimal lines of code for the end user.