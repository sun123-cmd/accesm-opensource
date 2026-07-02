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
from esm.packed_runtime import pack_token_batch, packed_mean_representations, enable_segment_reset_rope


def parse_args():
    p = argparse.ArgumentParser(description='Packed execution with shape-specialized compile cache.')
    p.add_argument('--model', default='esm2_t33_650M_UR50D')
    p.add_argument('--input', default='examples/data/some_proteins.fasta')
    p.add_argument('--sequence-col', default='Sequence')
    p.add_argument('--id-col', default='Design ID')
    p.add_argument('--threads', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=12)
    p.add_argument('--repeat', type=int, default=16)
    p.add_argument('--warmup', type=int, default=1)
    return p.parse_args()


def load_sequences(path: str, sequence_col: str, id_col: str):
    path_obj = Path(path)
    if path_obj.suffix.lower() in {'.fa', '.fasta'}:
        records = []
        label = None
        seq_chunks = []
        with path_obj.open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                if line.startswith('>'):
                    if label is not None:
                        records.append((label, ''.join(seq_chunks)))
                    label = line[1:]
                    seq_chunks = []
                else:
                    seq_chunks.append(line)
            if label is not None:
                records.append((label, ''.join(seq_chunks)))
        return records
    records = []
    with path_obj.open(newline='') as handle:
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
            repeated.append((f'{label}__rep{replica}', seq))
    return repeated


def arrival_batches(records, batch_size):
    return [records[i:i + batch_size] for i in range(0, len(records), batch_size)]


def main():
    args = parse_args()
    os.environ['OMP_NUM_THREADS'] = str(args.threads)
    os.environ['MKL_NUM_THREADS'] = str(args.threads)
    os.environ.setdefault('KMP_AFFINITY', 'granularity=fine,compact,1,0')
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    records = repeat_records(load_sequences(args.input, args.sequence_col, args.id_col), args.repeat)
    batches = arrival_batches(records, args.batch_size)

    model, alphabet = getattr(esm.pretrained, args.model)()
    model.eval()
    enable_segment_reset_rope(model)
    batch_converter = alphabet.get_batch_converter()

    prepared = []
    for batch in batches:
        _, _, tokens = batch_converter(batch)
        packed = pack_token_batch(tokens, model.padding_idx)
        sig = tuple(end - start for start, end in packed.seq_ranges)
        prepared.append((batch, packed, sig))

    runners = {}
    compiled_count = 0

    def make_runner(position_ids, attn_ranges):
        def run(tokens):
            model._accesm_segment_ctx.set_pack_metadata(position_ids, attn_ranges)
            out = packed_mean_representations(model, pack_token_batch(tokens, model.padding_idx))
            return out
        return run

    with torch.inference_mode():
        for _, packed, sig in prepared:
            if sig in runners:
                continue
            runner = make_runner(packed.position_ids, packed.attn_ranges)
            runners[sig] = torch.compile(runner)
            compiled_count += 1

        for _ in range(args.warmup):
            for _, packed, sig in prepared:
                runners[sig](packed.tokens)
            break

        latencies = []
        total_model_tokens = 0
        total_residues = 0
        t0 = time.perf_counter()
        for batch, packed, sig in prepared:
            tb = time.perf_counter()
            runners[sig](packed.tokens)
            latencies.append((time.perf_counter() - tb) * 1000.0)
            total_model_tokens += int(packed.tokens.numel())
            total_residues += sum(len(seq) for _, seq in batch)
        total_s = time.perf_counter() - t0

    payload = {
        'compiled_signatures': compiled_count,
        'batch_size': args.batch_size,
        'repeat': args.repeat,
        'threads': args.threads,
        'residues_per_second': total_residues / total_s,
        'sequences_per_second': len(records) / total_s,
        'model_tokens_per_second': total_model_tokens / total_s,
        'total_seconds': total_s,
        'batch_latency_ms': {
            'mean': float(sum(latencies)/len(latencies)),
            'median': float(sorted(latencies)[len(latencies)//2]),
            'p5': float(sorted(latencies)[max(0, int(len(latencies)*0.05)-1)]),
            'p95': float(sorted(latencies)[min(len(latencies)-1, int(len(latencies)*0.95))]),
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
