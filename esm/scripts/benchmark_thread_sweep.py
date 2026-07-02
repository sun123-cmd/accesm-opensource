import argparse
import ast
import json
import os
import subprocess
import sys


CHILD_SCRIPT = r"""
import os
import statistics
import time

import torch

from esm import CPUInferenceConfig, optimize_for_cpu_inference
from esm.model.esm2 import ESM2

threads = int(os.environ["BENCH_THREADS"])
seq_len = int(os.environ["BENCH_SEQ_LEN"])
fastpath = os.environ["BENCH_FASTPATH"] == "1"
torch.set_num_threads(threads)
torch.set_num_interop_threads(1)

tokens = torch.randint(4, 30, (1, seq_len), dtype=torch.long)
model = ESM2(num_layers=33, embed_dim=1280, attention_heads=20).eval()
model = optimize_for_cpu_inference(
    model,
    CPUInferenceConfig(
        fastpath=fastpath,
        threads=threads,
        interop_threads=1,
        prewarm_seq_lens=(),
        batch_size=1,
    ),
)

with torch.inference_mode():
    for _ in range(5):
        model(tokens)
    latencies = []
    for _ in range(10):
        t0 = time.perf_counter()
        model(tokens)
        latencies.append((time.perf_counter() - t0) * 1000.0)

print(
    {
        "seq_len": seq_len,
        "threads": threads,
        "fastpath": fastpath,
        "median_ms": statistics.median(latencies),
        "samples": latencies,
    }
)
"""


def parse_args():
    parser = argparse.ArgumentParser(description="Run serial thread sweeps for ESM CPU inference.")
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--threads", type=int, nargs="+", default=[8, 12, 16, 20])
    parser.add_argument("--disable-cpu-fastpath", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    base_env = os.environ.copy()
    results = []

    for seq_len in args.seq_lens:
        for threads in args.threads:
            env = base_env.copy()
            env["OMP_NUM_THREADS"] = str(threads)
            env["MKL_NUM_THREADS"] = str(threads)
            env["KMP_AFFINITY"] = "granularity=fine,compact,1,0"
            env["BENCH_THREADS"] = str(threads)
            env["BENCH_SEQ_LEN"] = str(seq_len)
            env["BENCH_FASTPATH"] = "0" if args.disable_cpu_fastpath else "1"
            out = subprocess.check_output([sys.executable, "-c", CHILD_SCRIPT], env=env, text=True)
            result = ast.literal_eval(out.strip())
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)

    print(json.dumps({"results": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
