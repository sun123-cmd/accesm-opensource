#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark vLLM pooling on online/offline schedulers.")
    p.add_argument("--model", required=True)
    p.add_argument("--input", default="examples/data/some_proteins.fasta")
    p.add_argument("--sequence-col", default="Sequence")
    p.add_argument("--id-col", default="Design ID")
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--scheduler", choices=["end_to_end", "arrival", "windowed"], required=True)
    p.add_argument("--window-size", type=int, default=32)
    p.add_argument("--warmup-epochs", type=int, default=1)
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
    out = []
    for replica in range(repeat):
        for label, seq in records:
            out.append((f"{label}__rep{replica}", seq))
    return out


def arrival_batches(records, batch_size):
    return [records[i:i + batch_size] for i in range(0, len(records), batch_size)]


def windowed_batches(records, batch_size, window_size):
    pending = list(records)
    batches = []
    while pending:
        window = pending[:window_size]
        if len(window) <= batch_size:
            batches.append(window)
            del pending[:len(window)]
            continue
        best_indices = None
        best_span = None
        lengths = [len(seq) for _, seq in window]
        for start in range(0, len(window) - batch_size + 1):
            chunk = lengths[start:start + batch_size]
            span = max(chunk) - min(chunk)
            if best_span is None or span < best_span:
                best_span = span
                best_indices = (start, start + batch_size)
        start, end = best_indices
        chosen = window[start:end]
        batches.append(chosen)
        del pending[start:end]
    return batches


def build_batches(records, scheduler, batch_size, window_size):
    if scheduler == "end_to_end":
        return arrival_batches(sorted(records, key=lambda item: len(item[1])), batch_size)
    if scheduler == "arrival":
        return arrival_batches(records, batch_size)
    return windowed_batches(records, batch_size, window_size)


def batch_shape_signatures(batches):
    signatures = []
    for batch in batches:
        max_len = max(len(seq) for _, seq in batch)
        signatures.append((len(batch), max_len + 2))
    return signatures


def percentile(values, q):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(len(ordered) * q) - 1))
    return float(ordered[idx])


def main():
    args = parse_args()
    from vllm import LLM

    records = repeat_records(load_sequences(args.input, args.sequence_col, args.id_col), args.repeat)
    batches = build_batches(records, args.scheduler, args.batch_size, args.window_size)
    signatures = batch_shape_signatures(batches)
    llm = LLM(model=args.model, runner="pooling", enforce_eager=True, disable_log_stats=True)

    warmup_started = time.perf_counter()
    for _ in range(args.warmup_epochs):
        for batch in batches:
            llm.encode([seq for _, seq in batch], pooling_task="embed", use_tqdm=False)
    warmup_seconds = time.perf_counter() - warmup_started

    latencies = []
    total_tokens = 0
    total_residues = 0
    started = time.perf_counter()
    for batch in batches:
        prompts = [seq for _, seq in batch]
        total_tokens += sum(len(seq) + 2 for seq in prompts)
        total_residues += sum(len(seq) for seq in prompts)
        t0 = time.perf_counter()
        llm.encode(prompts, pooling_task="embed", use_tqdm=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    total_s = time.perf_counter() - started

    payload = {
        "backend": "vllm",
        "scheduler": args.scheduler,
        "batch_size": args.batch_size,
        "repeat": args.repeat,
        "window_size": args.window_size,
        "shape_signatures": signatures,
        "setup_seconds": warmup_seconds,
        "num_sequences": len(records),
        "num_batches": len(batches),
        "total_seconds": total_s,
        "sequences_per_second": len(records) / total_s,
        "model_tokens_per_second": total_tokens / total_s,
        "residues_per_second": total_residues / total_s,
        "batch_latency_ms": {
            "mean": float(statistics.mean(latencies)),
            "median": float(statistics.median(latencies)),
            "p5": percentile(latencies, 0.05),
            "p95": percentile(latencies, 0.95),
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
