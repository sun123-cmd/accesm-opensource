#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import esm
from esm.packed_runtime import pack_token_batch, packed_mean_representations, enable_segment_reset_rope


def parse_args():
    p = argparse.ArgumentParser(description='Check packed pooled correctness against padded execution.')
    p.add_argument('--model', default='esm2_t33_650M_UR50D')
    p.add_argument('--input', default='examples/data/few_proteins.fasta')
    p.add_argument('--sequence-col', default='Sequence')
    p.add_argument('--id-col', default='Design ID')
    p.add_argument('--threads', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-batches', type=int, default=8)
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


def metrics(ref, other):
    ref = np.asarray(ref)
    other = np.asarray(other)
    diff = np.abs(ref - other)
    rows = []
    for a, b in zip(ref, other):
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        cos = float(np.dot(a, b) / (na * nb))
        rows.append(cos)
    return {
        'max_abs_error': float(diff.max()),
        'mean_abs_error': float(diff.mean()),
        'mean_cosine': float(np.mean(rows)),
        'min_cosine': float(np.min(rows)),
    }


def main():
    args = parse_args()
    os.environ['OMP_NUM_THREADS'] = str(args.threads)
    os.environ['MKL_NUM_THREADS'] = str(args.threads)
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    records = load_sequences(args.input, args.sequence_col, args.id_col)
    model, alphabet = getattr(esm.pretrained, args.model)()
    model = esm.optimize_for_cpu_inference(
        model,
        esm.CPUInferenceConfig(fastpath=True, threads=args.threads, interop_threads=1, prewarm_seq_lens=(), batch_size=args.batch_size, precision='fp32'),
    )
    model.eval()
    enable_segment_reset_rope(model)
    batch_converter = alphabet.get_batch_converter()

    results = []
    with torch.inference_mode():
        for bidx, start in enumerate(range(0, len(records), args.batch_size)):
            if bidx >= args.max_batches:
                break
            batch = records[start:start + args.batch_size]
            _, _, tokens = batch_converter(batch)
            padded = model(tokens, repr_layers=[], need_head_weights=False, return_logits=False, return_mean_embedding=True)['mean_representations']
            packed = packed_mean_representations(model, pack_token_batch(tokens, model.padding_idx))
            results.append({
                'batch_index': bidx,
                'batch_size': len(batch),
                'lengths': [len(seq) for _, seq in batch],
                **metrics(padded.cpu().numpy(), packed.cpu().numpy()),
            })

    agg = {
        k: float(np.mean([r[k] for r in results]))
        for k in ['max_abs_error', 'mean_abs_error', 'mean_cosine', 'min_cosine']
    }
    print(json.dumps({'batches': results, 'aggregate_mean': agg}, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
