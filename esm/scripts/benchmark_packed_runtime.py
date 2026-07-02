#!/usr/bin/env python3
import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import esm
from esm.packed_runtime import pack_token_batch, packed_mean_representations, enable_segment_reset_rope


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark packed exact pooled execution.")
    p.add_argument("--model", default="esm2_t33_650M_UR50D")
    p.add_argument("--input", default="examples/data/some_proteins.fasta")
    p.add_argument("--sequence-col", default="Sequence")
    p.add_argument("--id-col", default="Design ID")
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--sort-by-length", action="store_true")
    p.add_argument("--mode", choices=["padded", "packed"], default="packed")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--stream-buckets", default="")
    return p.parse_args()


def load_sequences(path: str, sequence_col: str, id_col: str):
    path_obj = Path(path)
    if path_obj.suffix.lower() in {".fa", ".fasta"}:
        records = []
        label = None
        seq_chunks = []
        with path_obj.open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if label is not None:
                        records.append((label, "".join(seq_chunks)))
                    label = line[1:]
                    seq_chunks = []
                else:
                    seq_chunks.append(line)
            if label is not None:
                records.append((label, "".join(seq_chunks)))
        return records
    records = []
    with path_obj.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            seq = row.get(sequence_col)
            if seq:
                records.append((row.get(id_col, str(len(records))), seq))
    return records


def repeat_records(records, repeat: int):
    if repeat <= 1:
        return records
    repeated = []
    for replica in range(repeat):
        for label, seq in records:
            repeated.append((f"{label}__rep{replica}", seq))
    return repeated


def main():
    args = parse_args()
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ.setdefault("KMP_AFFINITY", "granularity=fine,compact,1,0")
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    records = repeat_records(load_sequences(args.input, args.sequence_col, args.id_col), args.repeat)
    if args.sort_by_length:
        records = sorted(records, key=lambda x: len(x[1]))

    model, alphabet = getattr(esm.pretrained, args.model)()
    model = esm.optimize_for_cpu_inference(
        model,
        esm.CPUInferenceConfig(
            fastpath=True,
            threads=args.threads,
            interop_threads=1,
            prewarm_seq_lens=(),
            batch_size=args.batch_size,
            precision="fp32",
        ),
    )
    model.eval()
    enable_segment_reset_rope(model)
    batch_converter = alphabet.get_batch_converter()
    bucket_sizes = tuple(int(x) for x in args.stream_buckets.split(',') if x)

    def run_batch(batch):
        _, _, tokens = batch_converter(batch)
        if args.mode == "padded":
            return model(tokens, repr_layers=[], need_head_weights=False, return_logits=False, return_mean_embedding=True)["mean_representations"], tokens
        packed = pack_token_batch(tokens, model.padding_idx, bucket_sizes=bucket_sizes if bucket_sizes else None)
        return packed_mean_representations(model, packed), packed.tokens

    with torch.inference_mode():
        for _ in range(args.warmup):
            for start in range(0, len(records), args.batch_size):
                run_batch(records[start : start + args.batch_size])
            break

        latencies = []
        total_model_tokens = 0
        total_residues = 0
        t0 = time.perf_counter()
        for start in range(0, len(records), args.batch_size):
            batch = records[start : start + args.batch_size]
            tb = time.perf_counter()
            _, token_tensor = run_batch(batch)
            latencies.append((time.perf_counter() - tb) * 1000.0)
            total_model_tokens += int(token_tensor.numel())
            total_residues += sum(len(seq) for _, seq in batch)
        total_s = time.perf_counter() - t0

    payload = {
        "mode": args.mode,
        "model": args.model,
        "input": args.input,
        "batch_size": args.batch_size,
        "repeat": args.repeat,
        "sort_by_length": args.sort_by_length,
        "threads": args.threads,
        "stream_buckets": list(bucket_sizes),
        "num_sequences": len(records),
        "total_seconds": total_s,
        "sequences_per_second": len(records) / total_s,
        "model_tokens_per_second": total_model_tokens / total_s,
        "residues_per_second": total_residues / total_s,
        "batch_latency_ms": {
            "mean": float(statistics.mean(latencies)),
            "median": float(statistics.median(latencies)),
            "p5": float(sorted(latencies)[max(0, int(len(latencies)*0.05)-1)]),
            "p95": float(sorted(latencies)[min(len(latencies)-1, int(len(latencies)*0.95))]),
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
