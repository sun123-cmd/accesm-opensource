import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import csv
import json
import time
from collections import defaultdict

import torch

import esm


def parse_args():
    parser = argparse.ArgumentParser(description="Measure end-to-end ESM embedding throughput on a workload.")
    parser.add_argument("--model", type=str, default="esm2_t33_650M_UR50D")
    parser.add_argument(
        "--input",
        type=str,
        default="examples/lm-design/paper-data/data.csv",
        help="CSV or FASTA workload file.",
    )
    parser.add_argument("--sequence-col", type=str, default="Sequence")
    parser.add_argument("--id-col", type=str, default="Design ID")
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--sort-by-length",
        action="store_true",
        help="Sort sequences by length before batching to reduce padding waste.",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument(
        "--balanced-sharding",
        action="store_true",
        help="Assign sequences to shards by greedy residue balancing instead of round-robin.",
    )
    parser.add_argument(
        "--route-auto-policy",
        action="store_true",
        help="Route each sequence length bucket to its recommended CPU backend.",
    )
    parser.add_argument(
        "--profiles",
        type=str,
        nargs="+",
        default=["fp32", "auto", "dynamic_int8_ffn:keep_last=0"],
    )
    parser.add_argument(
        "--repr-only",
        action="store_true",
        help="Run representation extraction path without LM head logits.",
    )
    return parser.parse_args()


def parse_profile(spec: str):
    parts = spec.split(":")
    profile = {
        "precision": parts[0],
        "keep_last_layers_fp32": 4,
        "quantize_lm_head": False,
        "quantize_first_n_layers": None,
        "quantize_fc1": True,
        "quantize_fc2": True,
        "quantize_attention_projections": False,
    }
    for item in parts[1:]:
        key, value = item.split("=", 1)
        if key == "keep_last":
            profile["keep_last_layers_fp32"] = int(value)
        elif key == "first_n":
            profile["quantize_first_n_layers"] = int(value)
        elif key == "fc1":
            profile["quantize_fc1"] = bool(int(value))
        elif key == "fc2":
            profile["quantize_fc2"] = bool(int(value))
        elif key == "attn":
            profile["quantize_attention_projections"] = bool(int(value))
        elif key == "quantize_lm_head":
            profile["quantize_lm_head"] = bool(int(value))
        else:
            raise ValueError(f"Unknown profile option: {item}")
    return profile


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


def shard_records(records, shard_index: int, num_shards: int):
    if num_shards <= 1:
        return records
    return [record for idx, record in enumerate(records) if idx % num_shards == shard_index]


def balanced_shard_records(records, shard_index: int, num_shards: int):
    if num_shards <= 1:
        return records
    shards = [[] for _ in range(num_shards)]
    loads = [0 for _ in range(num_shards)]
    for record in sorted(records, key=lambda item: len(item[1]), reverse=True):
        target = min(range(num_shards), key=lambda idx: loads[idx])
        shards[target].append(record)
        loads[target] += len(record[1])
    return shards[shard_index]


def repeat_records(records, repeat: int):
    if repeat <= 1:
        return records
    repeated = []
    for replica in range(repeat):
        for label, seq in records:
            repeated.append((f"{label}__rep{replica}", seq))
    return repeated


def collect_prewarm_seq_lens(records, batch_size: int):
    if not records:
        return ()
    if batch_size <= 1:
        return tuple(sorted({len(seq) for _, seq in records}))
    lengths = {
        max(len(seq) for _, seq in records[start : start + batch_size])
        for start in range(0, len(records), batch_size)
    }
    return tuple(sorted(lengths))


def build_model(
    model_name: str,
    profile: dict,
    threads: int,
    seq_len_hint: int,
    batch_size: int,
    prewarm_seq_lens=None,
):
    model, alphabet = getattr(esm.pretrained, model_name)()
    if prewarm_seq_lens is None:
        prewarm_seq_lens = (seq_len_hint,)
    model = esm.optimize_for_cpu_inference(
        model,
        esm.CPUInferenceConfig(
            fastpath=True,
            threads=threads,
            interop_threads=None,
            prewarm_seq_lens=tuple(prewarm_seq_lens),
            batch_size=batch_size,
            precision=profile["precision"],
            keep_last_layers_fp32=profile["keep_last_layers_fp32"],
            quantize_lm_head=profile["quantize_lm_head"],
            quantize_first_n_layers=profile["quantize_first_n_layers"],
            quantize_fc1=profile["quantize_fc1"],
            quantize_fc2=profile["quantize_fc2"],
            quantize_attention_projections=profile["quantize_attention_projections"],
            seq_len_hint=seq_len_hint,
        ),
    )
    return model, alphabet


def run_workload(model, alphabet, records, batch_size: int, repr_only: bool = False):
    batch_converter = alphabet.get_batch_converter()
    model_tokens = 0
    residues = 0
    with torch.inference_mode():
        t0 = time.perf_counter()
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            _, _, tokens = batch_converter(batch)
            model_tokens += int(tokens.numel())
            residues += sum(len(seq) for _, seq in batch)
            if repr_only:
                _ = model(tokens, repr_layers=[], need_head_weights=False, return_logits=False, return_mean_embedding=True)["mean_representations"]
            else:
                model(tokens)
        total_s = time.perf_counter() - t0
    return total_s, model_tokens, residues


def route_records(records):
    buckets = defaultdict(list)
    for record in records:
        seq_len = len(record[1])
        cfg = esm.recommended_cpu_config(seq_len)
        key = (
            cfg.precision,
            cfg.threads,
            cfg.keep_last_layers_fp32,
            cfg.quantize_lm_head,
            cfg.quantize_first_n_layers,
            cfg.quantize_fc1,
            cfg.quantize_fc2,
            cfg.quantize_attention_projections,
        )
        buckets[key].append(record)
    return buckets


def main():
    args = parse_args()
    records = load_sequences(args.input, args.sequence_col, args.id_col)
    records = repeat_records(records, repeat=args.repeat)
    if args.balanced_sharding:
        records = balanced_shard_records(records, args.shard_index, args.num_shards)
    else:
        records = shard_records(records, args.shard_index, args.num_shards)
    if args.sort_by_length:
        records = sorted(records, key=lambda item: len(item[1]))
    seq_len_hint = max(len(seq) for _, seq in records)

    results = []
    if args.route_auto_policy:
        total_seconds = 0.0
        total_model_tokens = 0
        total_residues = 0
        routes = []
        for key, bucket_records in route_records(records).items():
            precision, threads, keep_last, quantize_lm_head, first_n, quantize_fc1, quantize_fc2, quantize_attn = key
            seq_len_hint = max(len(seq) for _, seq in bucket_records)
            torch.set_num_threads(threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
            profile = {
                "precision": precision,
                "keep_last_layers_fp32": keep_last,
                "quantize_lm_head": quantize_lm_head,
                "quantize_first_n_layers": first_n,
                "quantize_fc1": quantize_fc1,
                "quantize_fc2": quantize_fc2,
                "quantize_attention_projections": quantize_attn,
            }
            model, alphabet = build_model(
                args.model,
                profile,
                threads,
                seq_len_hint=seq_len_hint,
                batch_size=args.batch_size,
                prewarm_seq_lens=collect_prewarm_seq_lens(bucket_records, args.batch_size),
            )
            elapsed_s, model_tokens, residues = run_workload(model, alphabet, bucket_records, args.batch_size, repr_only=args.repr_only)
            total_seconds += elapsed_s
            total_model_tokens += model_tokens
            total_residues += residues
            routes.append(
                {
                    "profile": profile,
                    "threads": threads,
                    "num_sequences": len(bucket_records),
                    "seq_len_hint": seq_len_hint,
                    "seconds": elapsed_s,
                    "model_tokens": model_tokens,
                    "residues": residues,
                }
            )
        result = {
            "profile": {"precision": "auto_route"},
            "num_sequences": len(records),
            "seq_len_hint": seq_len_hint,
            "batch_size": args.batch_size,
            "total_seconds": total_seconds,
            "sequences_per_second": len(records) / total_seconds,
            "model_tokens_per_second": total_model_tokens / total_seconds,
            "residues_per_second": total_residues / total_seconds,
            "routes": routes,
            "shard_index": args.shard_index,
            "num_shards": args.num_shards,
            "repeat": args.repeat,
            "sort_by_length": args.sort_by_length,
            "balanced_sharding": args.balanced_sharding,
            "repr_only": args.repr_only,
        }
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)
    else:
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        for spec in args.profiles:
            profile = parse_profile(spec)
            model, alphabet = build_model(
                args.model,
                profile,
                args.threads,
                seq_len_hint=seq_len_hint,
                batch_size=args.batch_size,
                prewarm_seq_lens=collect_prewarm_seq_lens(records, args.batch_size),
            )
            total_s, model_tokens, residues = run_workload(model, alphabet, records, args.batch_size, repr_only=args.repr_only)
            result = {
                "profile": profile,
                "num_sequences": len(records),
                "seq_len_hint": seq_len_hint,
                "batch_size": args.batch_size,
                "total_seconds": total_s,
                "sequences_per_second": len(records) / total_s,
                "model_tokens_per_second": model_tokens / total_s,
                "residues_per_second": residues / total_s,
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "repeat": args.repeat,
                "sort_by_length": args.sort_by_length,
                "balanced_sharding": args.balanced_sharding,
            }
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)

    print(json.dumps({"input": args.input, "results": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
