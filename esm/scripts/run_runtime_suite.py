#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
import statistics
import subprocess
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Run ESM CPU runtime suite across backends and schedulers.")
    p.add_argument("--workspace", default="/home/sunwenhao/accesm/esm")
    p.add_argument("--input", default="examples/data/some_proteins.fasta")
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--window-size", type=int, default=32)
    p.add_argument("--model", default="esm2_t33_650M_UR50D")
    p.add_argument(
        "--vllm-model",
        default="/home/sunwenhao/accesm/esm/hf_export/esm2_t33_650M_UR50D_encoder",
    )
    p.add_argument("--backends", nargs="+", default=["accesm", "eager", "compile", "ort", "vllm"])
    p.add_argument("--schedulers", nargs="+", default=["end_to_end", "arrival", "windowed"])
    p.add_argument("--results-root", default="results")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--compile-shape-warmup-epochs", type=int, default=0)
    p.add_argument("--compile-settle-epochs", type=int, default=0)
    p.add_argument("--compile-sweep", action="store_true")
    p.add_argument(
        "--compile-modes",
        nargs="+",
        default=["default"],
        choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
    )
    p.add_argument(
        "--compile-dynamic-options",
        nargs="+",
        default=["false", "true"],
        choices=["false", "true"],
    )
    return p.parse_args()


def parse_last_json(stdout: str):
    decoder = json.JSONDecoder()
    idx = 0
    last = None
    while idx < len(stdout):
        start = stdout.find("{", idx)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(stdout[start:])
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(obj, dict):
            last = obj
        idx = start + end
    if last is None:
        raise RuntimeError(f"No JSON payload found.\nSTDOUT:\n{stdout}")
    return last


def metric_stats(values):
    if len(values) == 1:
        return {
            "median": float(values[0]),
            "mean": float(values[0]),
            "std": 0.0,
            "min": float(values[0]),
            "max": float(values[0]),
        }
    return {
        "median": float(statistics.median(values)),
        "mean": float(statistics.mean(values)),
        "std": float(statistics.stdev(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def aggregate_trials(trials, backend, scheduler):
    seqs = [trial["sequences_per_second"] for trial in trials]
    residues = [trial["residues_per_second"] for trial in trials]
    tokens = [trial["model_tokens_per_second"] for trial in trials]
    totals = [trial["total_seconds"] for trial in trials]
    setups = [trial.get("setup_seconds", 0.0) for trial in trials]
    batch_means = [trial["batch_latency_ms"]["mean"] for trial in trials]
    batch_medians = [trial["batch_latency_ms"]["median"] for trial in trials]
    batch_p95s = [trial["batch_latency_ms"]["p95"] for trial in trials]

    return {
        "backend": backend,
        "scheduler": scheduler,
        "num_trials": len(trials),
        "trial_results": trials,
        "num_sequences": trials[0]["num_sequences"],
        "num_batches": trials[0]["num_batches"],
        "batch_size": trials[0]["batch_size"],
        "repeat": trials[0]["repeat"],
        "threads": trials[0].get("threads"),
        "window_size": trials[0]["window_size"],
        "shape_signatures": trials[0].get("shape_signatures"),
        "setup_seconds": metric_stats(setups)["median"],
        "setup_seconds_stats": metric_stats(setups),
        "total_seconds": metric_stats(totals)["median"],
        "total_seconds_stats": metric_stats(totals),
        "sequences_per_second": metric_stats(seqs)["median"],
        "sequences_per_second_stats": metric_stats(seqs),
        "residues_per_second": metric_stats(residues)["median"],
        "residues_per_second_stats": metric_stats(residues),
        "model_tokens_per_second": metric_stats(tokens)["median"],
        "model_tokens_per_second_stats": metric_stats(tokens),
        "batch_latency_ms": {
            "mean": metric_stats(batch_means)["median"],
            "median": metric_stats(batch_medians)["median"],
            "p95": metric_stats(batch_p95s)["median"],
        },
        "compile_config": trials[0].get("compile_config"),
    }


def candidate_name(mode: str, dynamic: bool) -> str:
    suffix = "dynamic" if dynamic else "static"
    return f"{mode}_{suffix}"


def run_once(args, backend: str, scheduler: str, trial_idx: int, results_dir: Path, mode: str | None = None, dynamic: bool | None = None):
    if backend == "vllm":
        cmd = (
            f"source {shlex.quote(args.workspace)}/.venv-vllm-src-cpu311/bin/activate && "
            f"export PYTHONPATH={shlex.quote(args.workspace)}/vllm_source && "
            f"cd {shlex.quote(args.workspace)} && "
            f"python scripts/benchmark_runtime_vllm.py "
            f"--model {shlex.quote(args.vllm_model)} "
            f"--input {shlex.quote(args.input)} "
            f"--batch-size {args.batch_size} "
            f"--repeat {args.repeat} "
            f"--scheduler {shlex.quote(scheduler)} "
            f"--window-size {args.window_size} "
            f"--warmup-epochs {args.warmup_epochs}"
        )
        stem = f"{scheduler}_{backend}.trial{trial_idx}"
    else:
        cmd = (
            "source /home/sunwenhao/miniconda3/bin/activate esm >/dev/null 2>&1 && "
            f"cd {shlex.quote(args.workspace)} && "
            f"python scripts/benchmark_runtime_generic.py "
            f"--backend {shlex.quote(backend)} "
            f"--scheduler {shlex.quote(scheduler)} "
            f"--model {shlex.quote(args.model)} "
            f"--input {shlex.quote(args.input)} "
            f"--batch-size {args.batch_size} "
            f"--repeat {args.repeat} "
            f"--threads {args.threads} "
            f"--window-size {args.window_size} "
            f"--warmup-epochs {args.warmup_epochs} "
            f"--compile-shape-warmup-epochs {args.compile_shape_warmup_epochs} "
            f"--compile-settle-epochs {args.compile_settle_epochs}"
        )
        stem = f"{scheduler}_{backend}.trial{trial_idx}"
        if backend == "compile":
            selected_mode = mode or "default"
            selected_dynamic = bool(dynamic)
            cmd += f" --compile-mode {shlex.quote(selected_mode)}"
            if selected_dynamic:
                cmd += " --compile-dynamic"
            stem = f"{scheduler}_{backend}.{candidate_name(selected_mode, selected_dynamic)}.trial{trial_idx}"

    proc = subprocess.run(["bash", "-lc", cmd], text=True, capture_output=True)
    (results_dir / f"{stem}.stdout.txt").write_text(proc.stdout)
    (results_dir / f"{stem}.stderr.txt").write_text(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Run failed for scheduler={scheduler} backend={backend} trial={trial_idx}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    payload = parse_last_json(proc.stdout)
    (results_dir / f"{stem}.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def compile_candidates(args):
    if not args.compile_sweep:
        return [("default", False)]
    return [
        (mode, dynamic_text == "true")
        for mode in args.compile_modes
        for dynamic_text in args.compile_dynamic_options
    ]


def summarize_candidate(results_dir: Path, scheduler: str, candidate_label: str, payload: dict):
    path = results_dir / f"{scheduler}_compile.{candidate_label}.summary.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def main():
    args = parse_args()
    workspace = Path(args.workspace)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    results_dir = workspace / args.results_root / f"runtime_suite_{stamp}"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    rows = []
    for scheduler in args.schedulers:
        summary[scheduler] = {}
        for backend in args.backends:
            print(f"[run] scheduler={scheduler} backend={backend}", flush=True)
            if backend == "compile":
                candidate_summaries = {}
                best = None
                for mode, dynamic in compile_candidates(args):
                    label = candidate_name(mode, dynamic)
                    print(f"  [compile-candidate] {label}", flush=True)
                    trials = [
                        run_once(args, backend, scheduler, trial_idx, results_dir, mode=mode, dynamic=dynamic)
                        for trial_idx in range(args.trials)
                    ]
                    aggregated = aggregate_trials(trials, backend, scheduler)
                    aggregated["compile_candidate"] = label
                    candidate_summaries[label] = aggregated
                    summarize_candidate(results_dir, scheduler, label, aggregated)
                    if best is None or aggregated["residues_per_second"] > best["residues_per_second"]:
                        best = aggregated
                best["compile_candidates"] = candidate_summaries
                summary[scheduler][backend] = best
                rows.append({
                    "scheduler": scheduler,
                    "backend": backend,
                    "seq/s": best["sequences_per_second"],
                    "residues/s": best["residues_per_second"],
                    "tokens/s": best["model_tokens_per_second"],
                    "setup_s": best["setup_seconds"],
                    "std_residues": best["residues_per_second_stats"]["std"],
                    "note": best["compile_candidate"],
                })
                continue

            trials = [
                run_once(args, backend, scheduler, trial_idx, results_dir)
                for trial_idx in range(args.trials)
            ]
            aggregated = aggregate_trials(trials, backend, scheduler)
            summary[scheduler][backend] = aggregated
            rows.append({
                "scheduler": scheduler,
                "backend": backend,
                "seq/s": aggregated["sequences_per_second"],
                "residues/s": aggregated["residues_per_second"],
                "tokens/s": aggregated["model_tokens_per_second"],
                "setup_s": aggregated["setup_seconds"],
                "std_residues": aggregated["residues_per_second_stats"]["std"],
                "note": "",
            })

    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    lines = [
        "# Runtime Suite",
        "",
        f"- input: `{args.input}`",
        f"- batch_size: `{args.batch_size}`",
        f"- repeat: `{args.repeat}`",
        f"- threads: `{args.threads}`",
        f"- window_size: `{args.window_size}`",
        f"- trials: `{args.trials}`",
        f"- warmup_epochs: `{args.warmup_epochs}`",
        f"- compile_shape_warmup_epochs: `{args.compile_shape_warmup_epochs}`",
        f"- compile_settle_epochs: `{args.compile_settle_epochs}`",
        "",
        "| Scheduler | Backend | Seq/s (median) | Residues/s (median) | Residues/s std | Tokens/s (median) | Setup s (median) | Note |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['scheduler']} | {row['backend']} | {row['seq/s']:.2f} | {row['residues/s']:.2f} | "
            f"{row['std_residues']:.2f} | {row['tokens/s']:.2f} | {row['setup_s']:.2f} | {row['note']} |"
        )
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"results_dir": str(results_dir), "summary": str(results_dir / "summary.json")}, indent=2))


if __name__ == "__main__":
    main()
