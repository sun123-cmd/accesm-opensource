#!/usr/bin/env python3
"""Drive the crush-compile baseline matrix.

Runs accesm and torch.compile (dynamic / max-autotune) across
{end_to_end, arrival, windowed} schedulers on the single-socket
benchmark, collecting `residues_per_second` for each cell.

Dual-socket accesm windowed is also collected via the dual wrapper.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "todo_20260423" / "crush_e2e"
PY = "/home/sunwenhao/miniconda3/envs/esm/bin/python"
INPUT = str(REPO_ROOT / "examples" / "data" / "some_proteins.fasta")


def run_one(cmd, out_path, env=None):
    print(f"[run] {' '.join(cmd)} -> {out_path.name}", flush=True)
    t0 = time.time()
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    with out_path.open("wb") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=full_env, check=True)
    print(f"[ok]  elapsed {time.time()-t0:.1f}s", flush=True)


def parse_json_tail(out_path):
    """Extract the JSON payload printed at the end of the benchmark."""
    text = out_path.read_text()
    # Find last opening `{` at column 0 (json.dumps output is top-level dict)
    start = text.rfind("\n{\n")
    if start < 0:
        start = text.find("{")
    return json.loads(text[start:])


def single_socket_env(threads=20, node=0):
    return {
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "KMP_AFFINITY": "granularity=fine,compact,1,0",
        "OMP_WAIT_POLICY": "ACTIVE",
    }


def numa_cmd(node, cmd):
    return ["numactl", f"--cpunodebind={node}", f"--membind={node}"] + cmd


def accesm_bench(scheduler, tag, repeat=16, warmup=1, bucket_step=0, batch=12, threads=20, node=0):
    if scheduler == "end_to_end":
        # benchmark_runtime_generic handles sorted (end_to_end) for accesm
        cmd = [
            PY, "scripts/benchmark_runtime_generic.py",
            "--backend", "accesm", "--scheduler", "end_to_end",
            "--batch-size", str(batch), "--repeat", "4", "--threads", str(threads),
            "--warmup-epochs", "1",
            "--packed-bucket-step", str(bucket_step),
            "--prewarm-packed-totals", "1",
        ]
    else:
        cmd = [
            PY, "scripts/benchmark_windowed_packed.py",
            "--mode", "packed", "--scheduler", scheduler,
            "--batch-size", str(batch), "--repeat", str(repeat),
            "--warmup", str(warmup), "--threads", str(threads),
            "--packed-bucket-step", str(bucket_step),
            "--prewarm-packed-totals", "1",
        ]
    out_path = RESULTS_DIR / f"{tag}.json"
    run_one(numa_cmd(node, cmd), out_path, env=single_socket_env(threads, node))
    return out_path


def compile_bench(scheduler, tag, mode="default", dynamic=True, batch=12, threads=20, node=0):
    cmd = [
        PY, "scripts/benchmark_runtime_generic.py",
        "--backend", "compile", "--scheduler", scheduler,
        "--batch-size", str(batch), "--repeat", "4", "--threads", str(threads),
        "--warmup-epochs", "2",
        "--compile-mode", mode,
    ]
    if dynamic:
        cmd.append("--compile-dynamic")
    out_path = RESULTS_DIR / f"{tag}.json"
    run_one(numa_cmd(node, cmd), out_path, env=single_socket_env(threads, node))
    return out_path


def accesm_dual(scheduler, tag, repeat=16, batch=12):
    cmd = [
        PY, "scripts/benchmark_windowed_packed_dual.py",
        "--mode", "packed", "--scheduler", scheduler,
        "--batch-size", str(batch), "--repeat", str(repeat),
        "--threads-per-worker", "20",
        "--packed-bucket-step", "0",
        "--prewarm-packed-totals", "1",
    ]
    out_path = RESULTS_DIR / f"{tag}.json"
    run_one(cmd, out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-dual", action="store_true")
    parser.add_argument("--skip-autotune", action="store_true")
    parser.add_argument("--phase", default="baseline")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(str(REPO_ROOT))

    phase = args.phase
    results = {}

    # --- single socket accesm ---
    for sched in ["end_to_end", "arrival", "windowed"]:
        tag = f"{phase}.accesm.{sched}.single"
        out = accesm_bench(sched, tag)
        results[tag] = parse_json_tail(out)

    # --- single socket compile (dynamic default) ---
    for sched in ["end_to_end", "arrival", "windowed"]:
        tag = f"{phase}.compile_dynamic.{sched}.single"
        out = compile_bench(sched, tag, mode="default", dynamic=True)
        results[tag] = parse_json_tail(out)

    # --- single socket compile max-autotune (end_to_end only, it's the most common case to tune) ---
    if not args.skip_autotune:
        tag = f"{phase}.compile_autotune.end_to_end.single"
        out = compile_bench("end_to_end", tag, mode="max-autotune-no-cudagraphs", dynamic=True)
        results[tag] = parse_json_tail(out)

    # --- dual socket ---
    if not args.skip_dual:
        for sched in ["windowed", "arrival"]:
            tag = f"{phase}.accesm.{sched}.dual"
            out = accesm_dual(sched, tag)
            results[tag] = parse_json_tail(out)

    # summary
    def get_rps(d):
        # Accesm dual payload uses top-level residues_per_second; single-socket also top-level
        return d.get("residues_per_second", 0.0)

    summary = []
    for tag, payload in results.items():
        summary.append((tag, get_rps(payload)))
    summary.sort(key=lambda x: -x[1])

    matrix = {
        "phase": phase,
        "raw": {k: {
            "residues_per_second": get_rps(v),
            "total_seconds": v.get("total_seconds") or v.get("steady_state_seconds"),
            "num_sequences": v.get("num_sequences"),
        } for k, v in results.items()},
        "ranked": summary,
    }
    (RESULTS_DIR / f"{phase}_matrix.json").write_text(json.dumps(matrix, indent=2))

    print("\n=== Summary (residues/s) ===")
    for tag, rps in summary:
        print(f"  {rps:8.1f}   {tag}")


if __name__ == "__main__":
    main()
