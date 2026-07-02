#!/usr/bin/env python3
"""
AccESM — End-to-End Performance Benchmark Suite

Sweeps sequence lengths × backends, reporting latency and throughput.

Baselines:
  1. PyTorch Eager   (torch.no_grad, FP32, no compilation)
  2. torch.compile   (TorchInductor, max-autotune, CPU backend)
  3. AccESM Patched  (our AVX-512 fused attention via monkey-patch)

Usage:
    # Full sweep (needs esm2_t33_650M weights ~2.6 GB download)
    python experiments/run_benchmarks.py

    # Quick test with smaller model
    python experiments/run_benchmarks.py --model esm2_t6_8M_UR50D --seq-lens 64 128

    # Single-socket, NUMA-isolated (recommended for paper results)
    numactl --cpunodebind=0 --membind=0 python experiments/run_benchmarks.py
"""

import argparse
import ctypes
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "esm"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ============================================================================
# Cache-clearing utility
# ============================================================================

def clear_caches():
    """Flush CPU caches between benchmark runs to avoid L3 warmth artifacts."""
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    # Allocate and touch a large buffer to evict L3 contents.
    # Ice Lake L3 is 30 MB per socket; we sweep 64 MB to be safe.
    EVICT_SIZE = 64 * 1024 * 1024  # 64 MB
    evict_buf = bytearray(EVICT_SIZE)
    for i in range(0, EVICT_SIZE, 4096):
        evict_buf[i] = 0xFF
    del evict_buf
    gc.collect()


# ============================================================================
# Model loader
# ============================================================================

def load_model(model_name: str):
    """Load ESM-2 model and alphabet."""
    import esm
    loader = getattr(esm.pretrained, model_name)
    model, alphabet = loader()
    model.eval()
    return model, alphabet


def generate_tokens(alphabet, seq_len: int, batch_size: int = 1):
    """Generate random protein-like token sequences of exact length."""
    # Standard amino acid tokens (excluding special tokens)
    aa_tokens = [alphabet.get_idx(aa) for aa in "ACDEFGHIKLMNPQRSTVWY"
                 if alphabet.get_idx(aa) is not None]
    # Build tensor: [batch, seq_len] with CLS prefix and EOS suffix
    tokens = torch.zeros(batch_size, seq_len, dtype=torch.long)
    tokens[:, 0] = alphabet.cls_idx
    tokens[:, -1] = alphabet.eos_idx
    for b in range(batch_size):
        for i in range(1, seq_len - 1):
            tokens[b, i] = aa_tokens[torch.randint(len(aa_tokens), (1,)).item()]
    return tokens


# ============================================================================
# Benchmark runners
# ============================================================================

def benchmark_one(model, tokens, warmup: int = 5, repeats: int = 20):
    """Time a single forward pass, returning list of latencies in ms."""
    # Warmup
    for _ in range(warmup):
        with torch.no_grad():
            model(tokens)

    latencies = []
    for _ in range(repeats):
        clear_caches()
        torch.manual_seed(42)  # deterministic for reproducibility

        t0 = time.perf_counter()
        with torch.no_grad():
            model(tokens)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # ms

    return latencies


def run_eager(model, tokens, **kwargs):
    """Baseline 1: PyTorch Eager mode."""
    return benchmark_one(model, tokens, **kwargs)


def run_compile(model, tokens, **kwargs):
    """Baseline 2: torch.compile with TorchInductor (max-autotune)."""
    compiled_model = torch.compile(model, backend="inductor", mode="max-autotune")
    # torch.compile is lazy; force compilation with a warmup pass
    with torch.no_grad():
        compiled_model(tokens)
    return benchmark_one(compiled_model, tokens, **kwargs)


def run_accesm(model, tokens, **kwargs):
    """Baseline 3: AccESM patched model."""
    import accesm_patch
    accesm_patch.patch_esm2(verbose=False)
    result = benchmark_one(model, tokens, **kwargs)
    accesm_patch.unpatch_esm2(verbose=False)
    return result


# ============================================================================
# Main benchmark driver
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="AccESM Performance Benchmark")
    parser.add_argument("--model", type=str, default="esm2_t33_650M_UR50D",
                        help="ESM-2 model name (default: esm2_t33_650M_UR50D)")
    parser.add_argument("--seq-lens", type=int, nargs="+",
                        default=[128, 256, 512, 1024],
                        help="Sequence lengths to sweep")
    parser.add_argument("--warmup", type=int, default=5,
                        help="Warmup iterations per config")
    parser.add_argument("--repeats", type=int, default=20,
                        help="Timed iterations per config")
    parser.add_argument("--threads", type=int, default=20,
                        help="Number of PyTorch/OMP threads")
    parser.add_argument("--output", type=str, default="benchmark_results.json",
                        help="Output JSON file")
    parser.add_argument("--skip-compile", action="store_true",
                        help="Skip torch.compile baseline (can be slow)")
    args = parser.parse_args()

    # Thread configuration
    torch.set_num_threads(args.threads)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)

    print("=" * 72)
    print("AccESM Performance Benchmark Suite")
    print("=" * 72)
    print(f"  Model:          {args.model}")
    print(f"  Sequence lens:  {args.seq_lens}")
    print(f"  Warmup/Repeats: {args.warmup}/{args.repeats}")
    print(f"  Threads:        {args.threads}")
    print(f"  PyTorch:        {torch.__version__}")
    print(f"  Device:         CPU")
    print()

    # Load model
    print("Loading model... ", end="", flush=True)
    model, alphabet = load_model(args.model)
    head_dim = model.layers[0].self_attn.head_dim
    num_layers = len(model.layers)
    print(f"done ({num_layers} layers, head_dim={head_dim})")
    print()

    backends = [
        ("PyTorch Eager", run_eager),
    ]
    if not args.skip_compile:
        backends.append(("torch.compile", run_compile))
    backends.append(("AccESM (AVX-512)", run_accesm))

    results = {
        "meta": {
            "model": args.model,
            "num_layers": num_layers,
            "head_dim": head_dim,
            "threads": args.threads,
            "pytorch_version": torch.__version__,
            "warmup": args.warmup,
            "repeats": args.repeats,
        },
        "data": []
    }

    for seq_len in args.seq_lens:
        tokens = generate_tokens(alphabet, seq_len, batch_size=1)
        num_tokens = seq_len  # including special tokens

        print(f"--- Sequence Length = {seq_len} "
              f"(tokens shape: {tokens.shape}) ---")

        for backend_name, backend_fn in backends:
            # Reload model to ensure clean state (no compiled artifacts)
            if backend_name == "torch.compile":
                model_fresh, _ = load_model(args.model)
                model_fresh.eval()
                latencies = backend_fn(model_fresh, tokens,
                                       warmup=args.warmup, repeats=args.repeats)
                del model_fresh
            else:
                latencies = backend_fn(model, tokens,
                                       warmup=args.warmup, repeats=args.repeats)

            lat_arr = np.array(latencies)
            median_ms = float(np.median(lat_arr))
            p5_ms = float(np.percentile(lat_arr, 5))
            p95_ms = float(np.percentile(lat_arr, 95))
            throughput = num_tokens / (median_ms / 1000.0)  # tokens/sec

            print(f"  {backend_name:20s}  "
                  f"median={median_ms:8.2f} ms  "
                  f"P5/P95={p5_ms:.1f}/{p95_ms:.1f} ms  "
                  f"throughput={throughput:10.1f} tok/s")

            results["data"].append({
                "seq_len": seq_len,
                "backend": backend_name,
                "median_ms": round(median_ms, 3),
                "p5_ms": round(p5_ms, 3),
                "p95_ms": round(p95_ms, 3),
                "throughput_tok_per_s": round(throughput, 1),
                "all_latencies_ms": [round(x, 3) for x in latencies],
            })

            gc.collect()

        print()

    # Summary table
    print("=" * 72)
    print("SUMMARY — Median Latency (ms)")
    print("=" * 72)
    header = f"{'SeqLen':>8s}"
    for bn, _ in backends:
        header += f"  {bn:>20s}"
    header += f"  {'Speedup':>10s}"
    print(header)
    print("-" * len(header))

    for seq_len in args.seq_lens:
        row_data = {r["backend"]: r["median_ms"]
                    for r in results["data"] if r["seq_len"] == seq_len}
        row = f"{seq_len:8d}"
        eager_ms = row_data.get("PyTorch Eager", 0)
        accesm_ms = row_data.get("AccESM (AVX-512)", 0)
        for bn, _ in backends:
            ms = row_data.get(bn, 0)
            row += f"  {ms:20.2f}"
        speedup = eager_ms / accesm_ms if accesm_ms > 0 else 0
        row += f"  {speedup:10.2f}x"
        print(row)

    print()

    # Save results
    out_path = Path(args.output)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
