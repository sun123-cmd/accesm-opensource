#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import esm
from esm.packed_runtime import (
    enable_segment_reset_rope,
    pack_token_batch,
    packed_mean_representations,
    prewarm_packed_totals,
)


def parse_args():
    p = argparse.ArgumentParser(description="Online windowed scheduler benchmark for padded vs packed execution.")
    p.add_argument("--model", default="esm2_t33_650M_UR50D")
    p.add_argument("--input", default="examples/data/some_proteins.fasta")
    p.add_argument("--sequence-col", default="Sequence")
    p.add_argument("--id-col", default="Design ID")
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--window-size", type=int, default=32)
    p.add_argument("--mode", choices=["padded", "packed"], default="packed")
    p.add_argument("--scheduler", choices=["arrival", "windowed", "budget"], default="windowed")
    p.add_argument("--budget-tokens", type=int, default=0)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--stream-buckets", default="")
    # Bucketing step for packed total_tokens. 0 disables bucketing; otherwise we
    # round each batch's total up to the next multiple so oneDNN's
    # PackedLinearContext cache (keyed on total_tokens) sees a small set of
    # distinct sizes instead of a fresh one per batch.
    p.add_argument("--packed-bucket-step", type=int, default=0)
    p.add_argument("--prewarm-packed-totals", type=int, default=1,
                   help="If non-zero, prewarm oneDNN caches for every packed total before timing.")
    return p.parse_args()


def _bucket_totals_from_step(totals, step: int):
    if step <= 0:
        return []
    return sorted({((int(t) + step - 1) // step) * step for t in totals if int(t) > 0})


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


def arrival_batches(records, batch_size):
    return [records[i:i + batch_size] for i in range(0, len(records), batch_size)]


def budgeted_batches(records, batch_size, window_size, budget_tokens):
    pending = list(records)
    batches = []
    while pending:
        window = pending[:window_size]
        if budget_tokens <= 0:
            raise ValueError("budget_tokens must be > 0 for budget scheduler")
        candidates = sorted(enumerate(window), key=lambda x: len(x[1][1]), reverse=True)
        chosen_idx = []
        used = 0
        for idx, (_, seq) in candidates:
            cost = len(seq) + 2
            if not chosen_idx:
                chosen_idx.append(idx)
                used += cost
                continue
            if len(chosen_idx) >= batch_size:
                break
            if used + cost <= budget_tokens:
                chosen_idx.append(idx)
                used += cost
        if not chosen_idx:
            chosen_idx = [0]
        chosen_idx = sorted(chosen_idx)
        chosen = [window[i] for i in chosen_idx]
        batches.append(chosen)
        for i in reversed(chosen_idx):
            del pending[i]
    return batches

def windowed_batches(records, batch_size, window_size):
    pending = list(records)
    batches = []
    while pending:
        window = pending[:window_size]
        if len(window) <= batch_size:
            batches.append(window)
            del pending[:len(window)]
            continue
        lengths = [len(seq) for _, seq in window]
        best_start = 0
        best_span = None
        for i in range(0, len(window) - batch_size + 1):
            chunk = sorted(lengths[i:i + batch_size])
            span = chunk[-1] - chunk[0]
            if best_span is None or span < best_span:
                best_span = span
                best_start = i
        # choose a contiguous chunk in arrival order to keep the policy online and simple
        chosen = window[best_start:best_start + batch_size]
        batches.append(chosen)
        del pending[best_start:best_start + batch_size]
    return batches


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
    if args.scheduler == "arrival":
        batches = arrival_batches(records, args.batch_size)
    elif args.scheduler == "windowed":
        batches = windowed_batches(records, args.batch_size, args.window_size)
    else:
        batches = budgeted_batches(records, args.batch_size, args.window_size, args.budget_tokens)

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

    packed_totals_bucket_list = []
    if args.mode == "packed" and args.packed_bucket_step > 0:
        raw_totals = []
        for batch in batches:
            _, _, tokens = batch_converter(batch)
            lengths = tokens.ne(model.padding_idx).sum(-1).tolist()
            raw_totals.append(int(sum(lengths)))
        packed_totals_bucket_list = _bucket_totals_from_step(raw_totals, args.packed_bucket_step)

    prepared_batches = []
    for batch in batches:
        _, _, tokens = batch_converter(batch)
        if args.mode == "padded":
            prepared_batches.append((batch, tokens))
            continue

        effective_buckets = bucket_sizes if bucket_sizes else None
        if packed_totals_bucket_list:
            effective_buckets = tuple(packed_totals_bucket_list)
        prepared_batches.append((
            batch,
            pack_token_batch(tokens, model.padding_idx, bucket_sizes=effective_buckets),
        ))

    if args.mode == "packed" and args.prewarm_packed_totals:
        totals = [p.target_total_tokens for _, p in prepared_batches]
        prewarm_packed_totals(model, totals, batch_size=1)

    def run_prepared(prepared):
        batch, obj = prepared
        if args.mode == "padded":
            tokens = obj
            out = model(tokens, repr_layers=[], need_head_weights=False, return_logits=False, return_mean_embedding=True)["mean_representations"]
            return out, tokens, batch
        packed = obj
        out = packed_mean_representations(model, packed)
        return out, packed.tokens, batch

    with torch.inference_mode():
        for _ in range(args.warmup):
            for prepared in prepared_batches:
                run_prepared(prepared)
            break

        batch_latencies = []
        total_model_tokens = 0
        total_residues = 0
        t0 = time.perf_counter()
        for prepared in prepared_batches:
            tb = time.perf_counter()
            _, token_tensor, batch = run_prepared(prepared)
            batch_latencies.append((time.perf_counter() - tb) * 1000.0)
            total_model_tokens += int(token_tensor.numel())
            total_residues += sum(len(seq) for _, seq in batch)
        total_s = time.perf_counter() - t0

    payload = {
        "mode": args.mode,
        "scheduler": args.scheduler,
        "window_size": args.window_size,
        "budget_tokens": args.budget_tokens,
        "stream_buckets": list(bucket_sizes),
        "packed_bucket_step": int(args.packed_bucket_step),
        "packed_buckets": list(packed_totals_bucket_list),
        "prewarm_packed_totals": bool(args.prewarm_packed_totals),
        "model": args.model,
        "input": args.input,
        "batch_size": args.batch_size,
        "repeat": args.repeat,
        "threads": args.threads,
        "num_sequences": len(records),
        "num_batches": len(batches),
        "total_seconds": total_s,
        "sequences_per_second": len(records) / total_s,
        "model_tokens_per_second": total_model_tokens / total_s,
        "residues_per_second": total_residues / total_s,
        "batch_latency_ms": {
            "mean": float(sum(batch_latencies) / len(batch_latencies)),
            "median": float(sorted(batch_latencies)[len(batch_latencies)//2]),
            "p5": float(sorted(batch_latencies)[max(0, int(len(batch_latencies)*0.05)-1)]),
            "p95": float(sorted(batch_latencies)[min(len(batch_latencies)-1, int(len(batch_latencies)*0.95))]),
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
