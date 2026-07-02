import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Collect a runtime matrix for ICPP reporting.")
    parser.add_argument("--workspace", type=str, default="/home/sunwenhao/accesm/esm")
    return parser.parse_args()


def run_and_parse(cmd, cwd):
    proc = subprocess.run(
        ["/bin/bash", "-lc", cmd],
        cwd=cwd,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed: {cmd}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    for line in reversed(lines):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    raise RuntimeError(f"No JSON payload found for command: {cmd}\nSTDOUT:\n{proc.stdout}")


def main():
    args = parse_args()
    cwd = args.workspace

    cmds = {
        "ours_lmdesign_b1": (
            "source /home/sunwenhao/miniconda3/etc/profile.d/conda.sh && "
            "conda activate esm >/dev/null 2>&1 && "
            "OMP_NUM_THREADS=20 MKL_NUM_THREADS=20 KMP_AFFINITY=granularity=fine,compact,1,0 "
            "python scripts/workload_throughput.py --model esm2_t33_650M_UR50D "
            "--input examples/lm-design/paper-data/data.csv --profiles fp32 --threads 20 --batch-size 1"
        ),
        "ours_lmdesign_b8": (
            "source /home/sunwenhao/miniconda3/etc/profile.d/conda.sh && "
            "conda activate esm >/dev/null 2>&1 && "
            "OMP_NUM_THREADS=20 MKL_NUM_THREADS=20 KMP_AFFINITY=granularity=fine,compact,1,0 "
            "python scripts/workload_throughput.py --model esm2_t33_650M_UR50D "
            "--input examples/lm-design/paper-data/data.csv --profiles fp32 --threads 20 --batch-size 8"
        ),
        "ours_lmdesign_dual_b8": (
            "source /home/sunwenhao/miniconda3/etc/profile.d/conda.sh && "
            "conda activate esm >/dev/null 2>&1 && "
            "python scripts/workload_numa_runtime.py --model esm2_t33_650M_UR50D "
            "--input examples/lm-design/paper-data/data.csv --threads-per-worker 20 --batch-size 8 "
            "--nodes 0 1 --profiles fp32"
        ),
        "vllm_lmdesign_b1": (
            "source /home/sunwenhao/accesm/esm/.venv-vllm-src-cpu311/bin/activate && "
            "PYTHONPATH=/home/sunwenhao/accesm/esm/vllm_source "
            "python scripts/vllm_pooling_benchmark.py "
            "--model /home/sunwenhao/accesm/esm/hf_export/esm2_t33_650M_UR50D_encoder "
            "--input examples/lm-design/paper-data/data.csv --batch-size 1"
        ),
        "vllm_lmdesign_b8": (
            "source /home/sunwenhao/accesm/esm/.venv-vllm-src-cpu311/bin/activate && "
            "PYTHONPATH=/home/sunwenhao/accesm/esm/vllm_source "
            "python scripts/vllm_pooling_benchmark.py "
            "--model /home/sunwenhao/accesm/esm/hf_export/esm2_t33_650M_UR50D_encoder "
            "--input examples/lm-design/paper-data/data.csv --batch-size 8"
        ),
        "ours_mixed_unsorted_b8": (
            "source /home/sunwenhao/miniconda3/etc/profile.d/conda.sh && "
            "conda activate esm >/dev/null 2>&1 && "
            "OMP_NUM_THREADS=20 MKL_NUM_THREADS=20 KMP_AFFINITY=granularity=fine,compact,1,0 "
            "python scripts/workload_throughput.py --model esm2_t33_650M_UR50D "
            "--input examples/data/some_proteins.fasta --profiles fp32 --threads 20 --batch-size 8 --repeat 16"
        ),
        "ours_mixed_sorted_b8": (
            "source /home/sunwenhao/miniconda3/etc/profile.d/conda.sh && "
            "conda activate esm >/dev/null 2>&1 && "
            "OMP_NUM_THREADS=20 MKL_NUM_THREADS=20 KMP_AFFINITY=granularity=fine,compact,1,0 "
            "python scripts/workload_throughput.py --model esm2_t33_650M_UR50D "
            "--input examples/data/some_proteins.fasta --profiles fp32 --threads 20 --batch-size 8 --repeat 16 --sort-by-length"
        ),
        "ours_mixed_dual_sorted_balanced_b8": (
            "source /home/sunwenhao/miniconda3/etc/profile.d/conda.sh && "
            "conda activate esm >/dev/null 2>&1 && "
            "python scripts/workload_numa_runtime.py --model esm2_t33_650M_UR50D "
            "--input examples/data/some_proteins.fasta --threads-per-worker 20 --batch-size 8 "
            "--repeat 16 --sort-by-length --balanced-sharding --nodes 0 1 --profiles fp32"
        ),
    }

    results = {}
    for name, cmd in cmds.items():
        print(f"Running {name}...", file=sys.stderr, flush=True)
        results[name] = run_and_parse(cmd, cwd)

    out_dir = Path(cwd) / "results"
    out_dir.mkdir(exist_ok=True)
    json_path = out_dir / "icpp_runtime_matrix.json"
    md_path = out_dir / "icpp_runtime_matrix.md"
    json_path.write_text(json.dumps(results, indent=2, sort_keys=True))

    lines = [
        "# ICPP Runtime Matrix",
        "",
        "## Short-Sequence Design Workload",
        "",
        "| System | Batch | Seq/s | Tokens/s |",
        "| --- | ---: | ---: | ---: |",
        f"| Ours exact | 1 | {results['ours_lmdesign_b1']['results'][0]['sequences_per_second']:.2f} | {results['ours_lmdesign_b1']['results'][0]['model_tokens_per_second']:.2f} |",
        f"| Ours exact | 8 | {results['ours_lmdesign_b8']['results'][0]['sequences_per_second']:.2f} | {results['ours_lmdesign_b8']['results'][0]['model_tokens_per_second']:.2f} |",
        f"| Ours exact dual-socket | 8 | {results['ours_lmdesign_dual_b8']['sequences_per_second']:.2f} | {results['ours_lmdesign_dual_b8']['model_tokens_per_second']:.2f} |",
        f"| vLLM-CPU | 1 | {results['vllm_lmdesign_b1']['sequences_per_second']:.2f} | {results['vllm_lmdesign_b1']['tokens_per_second']:.2f} |",
        f"| vLLM-CPU | 8 | {results['vllm_lmdesign_b8']['sequences_per_second']:.2f} | {results['vllm_lmdesign_b8']['tokens_per_second']:.2f} |",
        "",
        "## Mixed-Length Natural Workload",
        "",
        "| System | Batch | Scheduling | Seq/s | Residues/s | Model Tokens/s |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
        f"| Ours exact | 8 | unsorted | {results['ours_mixed_unsorted_b8']['results'][0]['sequences_per_second']:.2f} | {results['ours_mixed_unsorted_b8']['results'][0]['residues_per_second']:.2f} | {results['ours_mixed_unsorted_b8']['results'][0]['model_tokens_per_second']:.2f} |",
        f"| Ours exact | 8 | sorted | {results['ours_mixed_sorted_b8']['results'][0]['sequences_per_second']:.2f} | {results['ours_mixed_sorted_b8']['results'][0]['residues_per_second']:.2f} | {results['ours_mixed_sorted_b8']['results'][0]['model_tokens_per_second']:.2f} |",
        f"| Ours exact dual-socket | 8 | sorted + balanced | {results['ours_mixed_dual_sorted_balanced_b8']['sequences_per_second']:.2f} | {results['ours_mixed_dual_sorted_balanced_b8']['residues_per_second']:.2f} | {results['ours_mixed_dual_sorted_balanced_b8']['model_tokens_per_second']:.2f} |",
        "",
    ]
    md_path.write_text("\n".join(lines))
    print(json.dumps({"json": str(json_path), "markdown": str(md_path)}, indent=2))


if __name__ == "__main__":
    main()
