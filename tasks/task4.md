# Phase 4: Operator Fusion, Online Softmax, and Topology-Aware NUMA Scaling

Our $Q \cdot K^T$ micro-kernel is achieving near 100% FMA port utilization with zero ZMM spilling. Now, we must scale this up to a full Attention Tile and handle the multi-core execution environment to complete our ICPP system story. 

### Target Hardware Physical Topology
We have extracted the actual NUMA topology of our dual-socket Xeon Silver 4316 server using `numactl -H`:
- **Node 0:** Physical cores `0-19`, Hyper-threaded cores `40-59`. Local RAM: 256GB.
- **Node 1:** Physical cores `20-39`, Hyper-threaded cores `60-79`. Local RAM: 256GB.
- **Cross-Node Distance:** 20 (Local is 10).

### Task 1: Online Softmax Fusion (Minimizing Memory Trips)
Writing the full $256 \times 256$ attention score matrix back to L2/DRAM is performance suicide. 
- Design an "Online Safe Softmax" strategy fused directly with our micro-kernel. 
- Explain how you will utilize the 11 reserved ZMM registers (from Phase 2) to maintain the running Max and Sum vectors for the 8 rows.
- **Precision Constraint:** Given our downstream biological regression tasks (e.g., predicting enzyme kinetics), outline an approach for the $Exp()$ computation. Can we use AVX-512 approximation intrinsics or a fast LUT-based approach that guarantees strict bounds on numerical error?

### Task 2: The Second Half — $S \cdot V$ Micro-kernel
Once we have the Softmax-normalized scores ($S$), we must compute $O = S \cdot V$.
- Design the register mapping for the $S \cdot V$ kernel. $S$ is now the "weights" (residing in registers) and $V$ is the streamed input.
- Since $head\_dim=64$, we still have that perfect 4-ZMM alignment. Propose an $M_r \times N_r$ tiling strategy that reuses $V$ blocks effectively across rows of $S$.

### Task 3: Hard-Pinning NUMA & OpenMP Scaling Strategy
Given the physical topology provided, cross-socket UPI traffic will destroy our AVX-512 throughput. Furthermore, using Hyper-Threaded cores (40-79) will cause L1/L2 cache and register thrashing.
- Design a "Multi-Instance / Independent Socket" inference scaling strategy. Instead of spanning one ESM inference task across 40 cores, propose how to pin Worker A strictly to Node 0 and Worker B strictly to Node 1 to process multiple protein sequences concurrently (maximize throughput).
- Provide the EXACT environment variables (`OMP_NUM_THREADS`, `OMP_PLACES`, `OMP_PROC_BIND`, `KMP_AFFINITY`) and `numactl --cpunodebind --membind` commands required to isolate the processes entirely to physical cores `0-19` and `20-39` respectively.

### Task 4: Dynamic "Power-Aware" Tile Scheduling
To mitigate Ice Lake's TDP-downclocking issue under heavy 512-bit FMA loads:
- Propose a "Warm-up and Steady-state" heuristic. 
- Design a lightweight mechanism that monitors the cycle-count-per-tile via the RDTSC harness. If performance degrades due to thermal throttling (e.g., dropping from 3.4GHz to 2.1GHz), how should the scheduler dynamically adjust the vectorization intensity or tile size to let the CPU cool down without stalling the pipeline?