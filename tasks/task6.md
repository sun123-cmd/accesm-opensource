# Phase 6: Rigorous Experimental Design & Benchmarking Harness

Our PyTorch C++ extension is fully integrated with the monkey-patch API. Before we even think about writing the paper, our absolute priority is to harvest bulletproof experimental data. 

Please act as a Senior HPC Performance Engineer. I need you to write the exact Python benchmarking scripts and define the profiling commands required to execute our "3-Dimensional Evaluation Matrix."

### Task 1: End-to-End Performance Sweep Script (Python)
Write a robust Python benchmark script (`run_benchmarks.py`) that uses our `accesm_patch`.
- **Sweep Range:** Sequence lengths $L \in \{256, 512, 1024, 2048\}$.
- **Baselines:** It must automate the comparison between:
  1. Native PyTorch.
  2. Intel Extension for PyTorch (IPEX).
  3. Our patched ESM-2 engine.
- **Metrics:** Measure and output median Latency (ms) for a single sequence, and Throughput (Tokens/sec) across multiple runs. Include cache-clearing mechanisms between runs to avoid artificial L3 cache hits.

### Task 2: Hardware Counter Profiling Commands (Linux)
We must prove our architectural claims (L2 cache residency and FMA port saturation).
- Provide the exact `perf stat` or `perf record` command-line arguments needed to measure:
  1. L1D and L2 cache miss rates.
  2. AVX-512 instruction mix (FP arithmetic intensity).
  3. Average core clock frequency (to track the TDP-downclocking penalty).

### Task 3: The Downstream Task Fidelity Harness
We must prove our FP32 micro-kernels and `_mm512_scalef_ps` approximations do not degrade biological signals.
- Draft a Python validation script (`validate_fidelity.py`).
- First, extract the $cls$ token and mean sequence embeddings from both the Native and Patched ESM-2 models for a set of test sequences, calculating their exact Cosine Similarity.
- Second, provide a mock scaffold demonstrating how these embeddings would be fed into a downstream LoRA regression model (e.g., predicting enzyme catalytic kinetics), asserting that the output values match the baseline strictly within a 1e-4 tolerance.