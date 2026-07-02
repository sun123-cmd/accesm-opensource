#!/usr/bin/env python3
import argparse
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


def parse_args():
    p = argparse.ArgumentParser(description='Online baseline benchmark for eager/compile.')
    p.add_argument('--backend', choices=['eager', 'compile'], required=True)
    p.add_argument('--model', default='esm2_t33_650M_UR50D')
    p.add_argument('--input', default='examples/data/some_proteins.fasta')
    p.add_argument('--batch-size', type=int, default=12)
    p.add_argument('--repeat', type=int, default=4)
    p.add_argument('--threads', type=int, default=20)
    p.add_argument('--scheduler', choices=['arrival', 'windowed'], default='arrival')
    p.add_argument('--window-size', type=int, default=32)
    return p.parse_args()


def load_fasta(path):
    records=[]; label=None; chunks=[]
    with open(path) as f:
        for line in f:
            line=line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if label is not None:
                    records.append((label, ''.join(chunks)))
                label=line[1:]
                chunks=[]
            else:
                chunks.append(line)
        if label is not None:
            records.append((label, ''.join(chunks)))
    return records


def repeat_records(records, repeat: int):
    out=[]
    for rep in range(repeat):
        for label, seq in records:
            out.append((f'{label}__rep{rep}', seq))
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
        lengths = [len(seq) for _, seq in window]
        best_start = 0
        best_span = None
        for i in range(0, len(window) - batch_size + 1):
            chunk = sorted(lengths[i:i + batch_size])
            span = chunk[-1] - chunk[0]
            if best_span is None or span < best_span:
                best_span = span
                best_start = i
        chosen = window[best_start:best_start + batch_size]
        batches.append(chosen)
        del pending[best_start:best_start + batch_size]
    return batches

class PooledWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__(); self.model=model
    def forward(self, tokens):
        return self.model(tokens, repr_layers=[], need_head_weights=False, return_logits=False, return_mean_embedding=True)['mean_representations']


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

    records = repeat_records(load_fasta(args.input), args.repeat)
    batches = arrival_batches(records, args.batch_size) if args.scheduler == 'arrival' else windowed_batches(records, args.batch_size, args.window_size)
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval()
    runner = PooledWrapper(model).eval()
    if args.backend == 'compile':
        runner = torch.compile(runner)
    bc = alphabet.get_batch_converter()

    with torch.inference_mode():
        for batch in batches:
            _, _, tokens = bc(batch)
            runner(tokens)
        latencies=[]
        total_tokens=0
        total_res=0
        t0=time.perf_counter()
        for batch in batches:
            _, _, tokens = bc(batch)
            tb=time.perf_counter()
            runner(tokens)
            latencies.append((time.perf_counter()-tb)*1000.0)
            total_tokens += int(tokens.numel())
            total_res += sum(len(seq) for _, seq in batch)
        total_s=time.perf_counter()-t0
    print(json.dumps({
        'backend': args.backend,
        'scheduler': args.scheduler,
        'batch_size': args.batch_size,
        'repeat': args.repeat,
        'threads': args.threads,
        'window_size': args.window_size,
        'residues_per_second': total_res/total_s,
        'sequences_per_second': len(records)/total_s,
        'model_tokens_per_second': total_tokens/total_s,
        'total_seconds': total_s,
        'batch_latency_ms': {
            'mean': float(sum(latencies)/len(latencies)),
            'median': float(sorted(latencies)[len(latencies)//2]),
            'p5': float(sorted(latencies)[max(0, int(len(latencies)*0.05)-1)]),
            'p95': float(sorted(latencies)[min(len(latencies)-1, int(len(latencies)*0.95))]),
        },
    }, indent=2))

if __name__ == '__main__':
    main()
