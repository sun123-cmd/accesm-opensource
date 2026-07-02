import argparse
import json
import subprocess
import sys
import time


def parse_args():
    parser = argparse.ArgumentParser(description="Run NUMA-aware multi-instance ESM throughput.")
    parser.add_argument("--model", type=str, default="esm2_t33_650M_UR50D")
    parser.add_argument(
        "--input",
        type=str,
        default="examples/lm-design/paper-data/data.csv",
    )
    parser.add_argument("--sequence-col", type=str, default="Sequence")
    parser.add_argument("--id-col", type=str, default="Design ID")
    parser.add_argument("--threads-per-worker", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--nodes", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--route-auto-policy", action="store_true")
    parser.add_argument("--profiles", type=str, nargs="+", default=["fp32"])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--sort-by-length", action="store_true")
    parser.add_argument("--balanced-sharding", action="store_true")
    parser.add_argument(
        "--repr-only",
        action="store_true",
        help="Run representation extraction path without LM head logits.",
    )
    return parser.parse_args()


def _extract_result(stdout: str):
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "results" in payload:
            return payload["results"][0]
        if isinstance(payload, dict) and "profile" in payload and "num_sequences" in payload:
            return payload
    raise RuntimeError(f"Could not parse worker output:\n{stdout}")


def main():
    args = parse_args()
    workers = []
    started = time.perf_counter()
    for shard_index, node in enumerate(args.nodes):
        cmd = [
            "numactl",
            f"--cpunodebind={node}",
            f"--membind={node}",
            sys.executable,
            "scripts/workload_throughput.py",
            "--model",
            args.model,
            "--input",
            args.input,
            "--sequence-col",
            args.sequence_col,
            "--id-col",
            args.id_col,
            "--threads",
            str(args.threads_per_worker),
            "--batch-size",
            str(args.batch_size),
            "--repeat",
            str(args.repeat),
            "--shard-index",
            str(shard_index),
            "--num-shards",
            str(len(args.nodes)),
        ]
        if args.sort_by_length:
            cmd.append("--sort-by-length")
        if args.balanced_sharding:
            cmd.append("--balanced-sharding")
        if args.route_auto_policy:
            cmd.append("--route-auto-policy")
        else:
            cmd.extend(["--profiles", *args.profiles])
        if args.repr_only:
            cmd.append("--repr-only")
        workers.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))

    worker_results = []
    total_sequences = 0
    total_model_tokens = 0
    total_residues = 0
    max_worker_seconds = 0.0
    for proc, node in zip(workers, args.nodes):
        stdout, stderr = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"Worker on node {node} failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}")
        payload = _extract_result(stdout)
        worker_results.append({"node": node, "result": payload})
        total_sequences += payload["num_sequences"]
        total_model_tokens += payload["model_tokens_per_second"] * payload["total_seconds"]
        total_residues += payload["residues_per_second"] * payload["total_seconds"]
        max_worker_seconds = max(max_worker_seconds, payload["total_seconds"])

    wall_seconds = time.perf_counter() - started
    if max_worker_seconds <= 0.0:
        max_worker_seconds = wall_seconds
    summary = {
        "model": args.model,
        "input": args.input,
        "nodes": args.nodes,
        "threads_per_worker": args.threads_per_worker,
        "batch_size": args.batch_size,
        "repeat": args.repeat,
        "sort_by_length": args.sort_by_length,
        "balanced_sharding": args.balanced_sharding,
        "repr_only": args.repr_only,
        "route_auto_policy": args.route_auto_policy,
        "wall_seconds": wall_seconds,
        "steady_state_seconds": max_worker_seconds,
        "num_sequences": total_sequences,
        "wall_sequences_per_second": total_sequences / wall_seconds,
        "wall_model_tokens_per_second": total_model_tokens / wall_seconds,
        "wall_residues_per_second": total_residues / wall_seconds,
        "sequences_per_second": total_sequences / max_worker_seconds,
        "model_tokens_per_second": total_model_tokens / max_worker_seconds,
        "residues_per_second": total_residues / max_worker_seconds,
        "workers": worker_results,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
