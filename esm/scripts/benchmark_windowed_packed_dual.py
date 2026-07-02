#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description='Dual-socket wrapper for windowed packed benchmark.')
    p.add_argument('--model', default='esm2_t33_650M_UR50D')
    p.add_argument('--input', default='examples/data/some_proteins.fasta')
    p.add_argument('--sequence-col', default='Sequence')
    p.add_argument('--id-col', default='Design ID')
    p.add_argument('--threads-per-worker', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--window-size', type=int, default=32)
    p.add_argument('--mode', choices=['padded', 'packed'], default='packed')
    p.add_argument('--scheduler', choices=['arrival', 'windowed'], default='windowed')
    p.add_argument('--nodes', type=int, nargs='+', default=[0, 1])
    p.add_argument('--packed-bucket-step', type=int, default=0)
    p.add_argument('--prewarm-packed-totals', type=int, default=1)
    return p.parse_args()


def load_fasta(path):
    records = []
    label = None
    seq_chunks = []
    with open(path) as handle:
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


def shard_records(records, shard_index, num_shards):
    return [record for idx, record in enumerate(records) if idx % num_shards == shard_index]


def write_fasta(path, records):
    with open(path, 'w') as f:
        for label, seq in records:
            f.write(f'>{label}\n{seq}\n')


def main():
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    package_root = script_dir.parent
    input_path = Path(args.input)
    if not input_path.exists() and (package_root / input_path).exists():
        input_path = package_root / input_path

    records = load_fasta(input_path)
    temp_dir = Path(tempfile.mkdtemp(prefix='accesm_packed_dual_'))
    workers = []
    started = time.perf_counter()
    for shard_index, node in enumerate(args.nodes):
        shard = shard_records(records, shard_index, len(args.nodes))
        shard_path = temp_dir / f'shard_{shard_index}.fasta'
        write_fasta(shard_path, shard)
        cmd = [
            'numactl', f'--cpunodebind={node}', f'--membind={node}',
            sys.executable, str(script_dir / 'benchmark_windowed_packed.py'),
            '--model', args.model,
            '--input', str(shard_path),
            '--threads', str(args.threads_per_worker),
            '--batch-size', str(args.batch_size),
            '--repeat', str(args.repeat),
            '--window-size', str(args.window_size),
            '--mode', args.mode,
            '--scheduler', args.scheduler,
            '--packed-bucket-step', str(args.packed_bucket_step),
            '--prewarm-packed-totals', str(args.prewarm_packed_totals),
        ]
        workers.append(
            (
                node,
                subprocess.Popen(
                    cmd,
                    cwd=str(package_root),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                ),
            )
        )

    results = []
    total_sequences = 0
    total_model_tokens = 0.0
    total_residues = 0.0
    max_worker_seconds = 0.0
    for node, proc in workers:
        stdout, stderr = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f'worker {node} failed\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}')
        payload = json.loads(stdout)
        results.append({'node': node, 'result': payload})
        total_sequences += payload['num_sequences']
        total_model_tokens += payload['model_tokens_per_second'] * payload['total_seconds']
        total_residues += payload['residues_per_second'] * payload['total_seconds']
        max_worker_seconds = max(max_worker_seconds, payload['total_seconds'])

    wall_seconds = time.perf_counter() - started
    if max_worker_seconds <= 0.0:
        max_worker_seconds = wall_seconds
    summary = {
        'mode': args.mode,
        'scheduler': args.scheduler,
        'window_size': args.window_size,
        'nodes': args.nodes,
        'threads_per_worker': args.threads_per_worker,
        'batch_size': args.batch_size,
        'repeat': args.repeat,
        'wall_seconds': wall_seconds,
        'steady_state_seconds': max_worker_seconds,
        'num_sequences': total_sequences,
        'wall_sequences_per_second': total_sequences / wall_seconds,
        'wall_model_tokens_per_second': total_model_tokens / wall_seconds,
        'wall_residues_per_second': total_residues / wall_seconds,
        'sequences_per_second': total_sequences / max_worker_seconds,
        'model_tokens_per_second': total_model_tokens / max_worker_seconds,
        'residues_per_second': total_residues / max_worker_seconds,
        'workers': results,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
