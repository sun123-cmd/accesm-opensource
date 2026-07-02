#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from pathlib import Path

import torch

import esm
from esm.packed_runtime import enable_segment_reset_rope, pack_token_batch, packed_mean_representations


def parse_args():
    p = argparse.ArgumentParser(description="Compare compile and AccESM execution modes on the same end-to-end workload.")
    p.add_argument("--input", default="examples/data/some_proteins.fasta")
    p.add_argument("--sequence-col", default="Sequence")
    p.add_argument("--id-col", default="Design ID")
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--warmup-epochs", type=int, default=3)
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


def end_to_end_batches(records, batch_size: int):
    ordered = sorted(records, key=lambda item: len(item[1]))
    return [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]


def benchmark(name, batches, run_batch, warmup_epochs: int):
    with torch.inference_mode():
        for _ in range(warmup_epochs):
            for batch in batches:
                run_batch(batch)

        latencies = []
        total_tokens = 0
        total_residues = 0
        started = time.perf_counter()
        for batch in batches:
            t0 = time.perf_counter()
            _, token_tensor = run_batch(batch)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            total_tokens += int(token_tensor.numel())
            total_residues += sum(len(seq) for _, seq in batch)
        total_s = time.perf_counter() - started

    return {
        "name": name,
        "residues_per_second": total_residues / total_s,
        "model_tokens_per_second": total_tokens / total_s,
        "sequences_per_second": sum(len(batch) for batch in batches) / total_s,
        "total_seconds": total_s,
        "batch_latency_ms": {
            "mean": float(statistics.mean(latencies)),
            "median": float(statistics.median(latencies)),
        },
    }


def benchmark_prebuilt(name, prepared_batches, run_batch, warmup_epochs: int):
    with torch.inference_mode():
        for _ in range(warmup_epochs):
            for prepared in prepared_batches:
                run_batch(prepared)

        latencies = []
        total_tokens = 0
        total_residues = 0
        started = time.perf_counter()
        for prepared in prepared_batches:
            t0 = time.perf_counter()
            _, token_count, residue_count, batch_size = run_batch(prepared)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            total_tokens += int(token_count)
            total_residues += int(residue_count)
        total_s = time.perf_counter() - started

    return {
        "name": name,
        "residues_per_second": total_residues / total_s,
        "model_tokens_per_second": total_tokens / total_s,
        "sequences_per_second": sum(batch_size for _, _, _, batch_size in prepared_batches) / total_s,
        "total_seconds": total_s,
        "batch_latency_ms": {
            "mean": float(statistics.mean(latencies)),
            "median": float(statistics.median(latencies)),
        },
    }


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
    batches = end_to_end_batches(records, args.batch_size)

    base_model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    batch_converter = alphabet.get_batch_converter()

    class PooledWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, tokens):
            return self.model(
                tokens,
                repr_layers=[],
                need_head_weights=False,
                return_logits=False,
                return_mean_embedding=True,
            )["mean_representations"]

    compile_runner = torch.compile(PooledWrapper(base_model.eval()).eval(), dynamic=False)

    def run_compile(batch):
        _, _, tokens = batch_converter(batch)
        return compile_runner(tokens), tokens

    packed_model, packed_alpha = esm.pretrained.esm2_t33_650M_UR50D()
    packed_model = esm.optimize_for_cpu_inference(
        packed_model,
        esm.CPUInferenceConfig(
            fastpath=True,
            threads=args.threads,
            interop_threads=1,
            prewarm_seq_lens=(),
            batch_size=args.batch_size,
            precision="fp32",
        ),
    )
    packed_model.eval()
    enable_segment_reset_rope(packed_model)
    packed_converter = packed_alpha.get_batch_converter()

    def run_packed(batch):
        _, _, tokens = packed_converter(batch)
        packed = pack_token_batch(tokens, packed_model.padding_idx)
        return packed_mean_representations(packed_model, packed), packed.tokens

    padded_model, padded_alpha = esm.pretrained.esm2_t33_650M_UR50D()
    padded_model = esm.optimize_for_cpu_inference(
        padded_model,
        esm.CPUInferenceConfig(
            fastpath=True,
            threads=args.threads,
            interop_threads=1,
            prewarm_seq_lens=(),
            batch_size=args.batch_size,
            precision="fp32",
        ),
    )
    padded_model.eval()
    padded_converter = padded_alpha.get_batch_converter()

    def run_padded(batch):
        _, _, tokens = padded_converter(batch)
        out = padded_model(
            tokens,
            repr_layers=[],
            need_head_weights=False,
            return_logits=False,
            return_mean_embedding=True,
        )["mean_representations"]
        return out, tokens

    results = [
        benchmark("compile", batches, run_compile, args.warmup_epochs),
        benchmark("accesm_packed", batches, run_packed, args.warmup_epochs),
        benchmark("accesm_padded", batches, run_padded, args.warmup_epochs),
    ]

    compile_prebuilt = []
    for batch in batches:
        _, _, tokens = batch_converter(batch)
        residue_count = sum(len(seq) for _, seq in batch)
        compile_prebuilt.append((tokens, int(tokens.numel()), residue_count, len(batch)))

    packed_prebuilt = []
    for batch in batches:
        _, _, tokens = packed_converter(batch)
        packed = pack_token_batch(tokens, packed_model.padding_idx)
        residue_count = sum(len(seq) for _, seq in batch)
        packed_prebuilt.append((packed, int(packed.tokens.numel()), residue_count, len(batch)))

    def run_compile_prebuilt(prepared):
        tokens, token_count, residue_count, batch_size = prepared
        out = compile_runner(tokens)
        return out, token_count, residue_count, batch_size

    def run_packed_prebuilt(prepared):
        packed, token_count, residue_count, batch_size = prepared
        out = packed_mean_representations(packed_model, packed)
        return out, token_count, residue_count, batch_size

    results.extend(
        [
            benchmark_prebuilt("compile_prebuilt", compile_prebuilt, run_compile_prebuilt, args.warmup_epochs),
            benchmark_prebuilt("accesm_packed_prebuilt", packed_prebuilt, run_packed_prebuilt, args.warmup_epochs),
        ]
    )
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
