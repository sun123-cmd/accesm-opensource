#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import esm
from esm.packed_runtime import (
    enable_segment_reset_rope,
    pack_token_batch,
    packed_mean_representations,
    prewarm_packed_totals,
)


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark generic CPU backends for ESM pooled embedding.")
    p.add_argument("--backend", choices=["eager", "compile", "accesm", "ort"], required=True)
    p.add_argument("--scheduler", choices=["end_to_end", "arrival", "windowed"], required=True)
    p.add_argument("--model", default="esm2_t33_650M_UR50D")
    p.add_argument("--input", default="examples/data/some_proteins.fasta")
    p.add_argument("--sequence-col", default="Sequence")
    p.add_argument("--id-col", default="Design ID")
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--window-size", type=int, default=32)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--compile-shape-warmup-epochs", type=int, default=0)
    p.add_argument("--compile-settle-epochs", type=int, default=0)
    p.add_argument("--compile-dynamic", action="store_true")
    p.add_argument(
        "--compile-mode",
        default="default",
        choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
    )
    p.add_argument(
        "--onnx-path",
        default=os.environ.get(
            "ACCESM_ONNX_PATH",
            "onnx_export/esm2_t33_650M_UR50D_pooled_op18.onnx",
        ),
    )
    p.add_argument(
        "--packed-bucket-step", type=int, default=0,
        help="For backend=accesm: round each batch's total_tokens up to the next "
             "multiple of this step, then prewarm oneDNN caches for all buckets. 0 disables.",
    )
    p.add_argument(
        "--prewarm-packed-totals", type=int, default=1,
        help="For backend=accesm: if non-zero, prewarm PackedLinearContext for every "
             "distinct total_tokens we will actually run before timing starts.",
    )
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


class ExportPooledWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model.eval()

    def forward(self, tokens):
        return self.model(
            tokens,
            repr_layers=[],
            need_head_weights=False,
            return_logits=False,
            return_mean_embedding=True,
        )["mean_representations"]


def ensure_onnx_export(model_name: str, onnx_path: str):
    path = Path(onnx_path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    model, _ = getattr(esm.pretrained, model_name)()
    model.eval()
    wrapper = ExportPooledWrapper(model).eval()
    example = torch.randint(4, 30, (2, 64), dtype=torch.long)
    example[:, 0] = 0
    example[:, -1] = 2
    torch.onnx.export(
        wrapper,
        (example,),
        path.as_posix(),
        input_names=["tokens"],
        output_names=["mean_representations"],
        dynamic_axes={
            "tokens": {0: "batch", 1: "seq"},
            "mean_representations": {0: "batch"},
        },
        opset_version=18,
    )
    return path


def build_runner(args, _planned_batches_for_runner=None):
    if _planned_batches_for_runner is None:
        _planned_batches_for_runner = []
    batch_converter = None
    if args.backend == "ort":
        onnx_path = ensure_onnx_export(args.model, args.onnx_path)
        alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
        batch_converter = alphabet.get_batch_converter()
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = args.threads
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(onnx_path.as_posix(), sess_options=sess_options, providers=["CPUExecutionProvider"])

        def run_batch(batch):
            nonlocal batch_converter
            _, _, tokens = batch_converter(batch)
            outputs = session.run(None, {"tokens": tokens.numpy().astype(np.int64)})
            return outputs[0], tokens

        return run_batch

    model, alphabet = getattr(esm.pretrained, args.model)()
    model.eval()
    batch_converter = alphabet.get_batch_converter()
    if args.backend == "accesm":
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

        # Precompute target_total_tokens for every planned batch so we can
        # (a) apply fixed bucketing, and (b) prewarm oneDNN's
        # PackedLinearContext cache before any timed work.
        bucket_step = int(args.packed_bucket_step)
        if bucket_step > 0:
            raw_totals = []
            for batch in _planned_batches_for_runner:
                _, _, tokens = batch_converter(batch)
                lengths = tokens.ne(model.padding_idx).sum(-1).tolist()
                raw_totals.append(int(sum(lengths)))
            bucket_tuple = tuple(sorted({
                ((t + bucket_step - 1) // bucket_step) * bucket_step
                for t in raw_totals
            }))
        else:
            bucket_tuple = None

        if args.prewarm_packed_totals:
            planned_totals = []
            for batch in _planned_batches_for_runner:
                _, _, tokens = batch_converter(batch)
                packed = pack_token_batch(tokens, model.padding_idx,
                                          bucket_sizes=bucket_tuple)
                planned_totals.append(int(packed.target_total_tokens))
            prewarm_packed_totals(model, planned_totals, batch_size=1)

        def run_batch(batch):
            nonlocal batch_converter
            _, _, tokens = batch_converter(batch)
            packed = pack_token_batch(tokens, model.padding_idx,
                                      bucket_sizes=bucket_tuple)
            outputs = packed_mean_representations(model, packed)
            return outputs, packed.tokens

        return run_batch

    runner = PooledWrapper(model).eval()
    if args.backend == "compile":
        compile_kwargs = {"dynamic": args.compile_dynamic}
        if args.compile_mode != "default":
            compile_kwargs["mode"] = args.compile_mode
        runner = torch.compile(runner, **compile_kwargs)

    def run_batch(batch):
        nonlocal batch_converter
        _, _, tokens = batch_converter(batch)
        outputs = runner(tokens)
        return outputs, tokens

    return run_batch


def percentile(values, q):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(len(ordered) * q) - 1))
    return float(ordered[idx])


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
    batches = build_batches(records, args.scheduler, args.batch_size, args.window_size)
    signatures = batch_shape_signatures(batches)
    run_batch = build_runner(args, _planned_batches_for_runner=batches)

    with torch.inference_mode():
        warmup_started = time.perf_counter()
        if args.backend == "compile" and (
            args.compile_shape_warmup_epochs > 0 or args.compile_settle_epochs > 0
        ):
            for _ in range(args.compile_shape_warmup_epochs):
                for batch in batches:
                    run_batch(batch)
            for _ in range(args.compile_settle_epochs):
                for batch in batches:
                    run_batch(batch)
        else:
            for _ in range(args.warmup_epochs):
                for batch in batches:
                    run_batch(batch)
        warmup_seconds = time.perf_counter() - warmup_started

        latencies = []
        total_model_tokens = 0
        total_residues = 0
        started = time.perf_counter()
        for batch in batches:
            t0 = time.perf_counter()
            _, token_tensor = run_batch(batch)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            total_model_tokens += int(token_tensor.numel())
            total_residues += sum(len(seq) for _, seq in batch)
        total_s = time.perf_counter() - started

    payload = {
        "backend": args.backend,
        "scheduler": args.scheduler,
        "batch_size": args.batch_size,
        "repeat": args.repeat,
        "threads": args.threads,
        "window_size": args.window_size,
        "shape_signatures": signatures,
        "setup_seconds": warmup_seconds,
        "num_sequences": len(records),
        "num_batches": len(batches),
        "total_seconds": total_s,
        "sequences_per_second": len(records) / total_s,
        "model_tokens_per_second": total_model_tokens / total_s,
        "residues_per_second": total_residues / total_s,
        "compile_config": {
            "dynamic": bool(args.compile_dynamic),
            "mode": args.compile_mode,
            "shape_warmup_epochs": args.compile_shape_warmup_epochs,
            "settle_epochs": args.compile_settle_epochs,
        } if args.backend == "compile" else None,
        "accesm_config": {
            "packed_bucket_step": int(args.packed_bucket_step),
            "prewarm_packed_totals": bool(args.prewarm_packed_totals),
        } if args.backend == "accesm" else None,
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
