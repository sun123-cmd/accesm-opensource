import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import json
import os
import statistics
import time

import torch

import esm
from esm import cpu_fastpath
from esm import CPUInferenceConfig, optimize_for_cpu_inference
from esm.model.esm2 import ESM2


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark the ESM CPU attention fastpath.")
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--compile-settle-iters",
        type=int,
        default=5,
        help="Extra post-compile runs excluded from steady-state timing.",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="fp32",
        choices=["fp32", "dynamic_int8_ffn", "dynamic_int8_ffn_attn", "auto"],
        help="CPU precision profile.",
    )
    parser.add_argument(
        "--keep-last-layers-fp32",
        type=int,
        default=4,
        help="Number of final transformer layers kept in FP32 for selective dynamic INT8.",
    )
    parser.add_argument(
        "--quantize-lm-head",
        action="store_true",
        help="Also quantize the LM head dense projection in dynamic INT8 mode.",
    )
    parser.add_argument(
        "--quantize-first-n-layers",
        type=int,
        default=None,
        help="Only quantize the first N transformer layers in dynamic INT8 mode.",
    )
    parser.add_argument(
        "--no-quantize-fc1",
        action="store_true",
        help="Disable fc1 quantization in dynamic INT8 mode.",
    )
    parser.add_argument(
        "--no-quantize-fc2",
        action="store_true",
        help="Disable fc2 quantization in dynamic INT8 mode.",
    )
    parser.add_argument(
        "--quantize-attention-proj",
        action="store_true",
        help="Also quantize q/k/v/out projections in selected transformer layers.",
    )
    parser.add_argument("--disable-cpu-fastpath", action="store_true")
    parser.add_argument(
        "--repr-only",
        action="store_true",
        help="Benchmark representation extraction path without LM head logits.",
    )
    parser.add_argument(
        "--prewarm-seq-lens",
        type=int,
        nargs="*",
        default=[],
        help="Optional sequence lengths to prepack before benchmarking.",
    )
    parser.add_argument(
        "--no-auto-prewarm",
        action="store_true",
        help="Do not automatically prewarm all benchmarked sequence lengths.",
    )
    parser.add_argument(
        "--pretrained-model",
        type=str,
        default="",
        help="Optional esm.pretrained loader name such as esm2_t33_650M_UR50D.",
    )
    parser.add_argument(
        "--disable-pooled-path",
        action="store_true",
        help="When repr-only is enabled, use the generic repr-layer path instead of the pooled fast path.",
    )
    parser.add_argument(
        "--disable-packed-weights",
        action="store_true",
        help="Disable mkldnn packed-weight reuse in the CPU fastpath.",
    )
    parser.add_argument(
        "--disable-native-contexts",
        action="store_true",
        help="Disable native PackedLinearContext reuse while leaving packed weights enabled.",
    )
    parser.add_argument(
        "--disable-attention-fastpath",
        action="store_true",
        help="Disable attention fastpath while keeping other CPU fastpaths enabled.",
    )
    parser.add_argument(
        "--disable-ffn-fastpath",
        action="store_true",
        help="Disable FFN fastpath while keeping other CPU fastpaths enabled.",
    )
    parser.add_argument(
        "--report-first-run",
        action="store_true",
        help="Measure and report the first inference latency before warmup.",
    )
    return parser.parse_args()


def build_model(pretrained_model: str):
    if pretrained_model:
        model, _ = getattr(esm.pretrained, pretrained_model)()
        return model
    return ESM2(num_layers=33, embed_dim=1280, attention_heads=20)


def _manual_mean_pool_from_repr(model: torch.nn.Module, tokens: torch.Tensor):
    layer_idx = getattr(model, "num_layers", None)
    out = model(tokens, repr_layers=[layer_idx], need_head_weights=False, return_logits=False)
    reps = out["representations"][layer_idx]
    batch_lens = (tokens != model.padding_idx).sum(1)
    pooled = []
    for i, tokens_len in enumerate(batch_lens):
        pooled.append(reps[i, 1 : tokens_len - 1].mean(0))
    return torch.stack(pooled, dim=0)


def apply_ablation_flags(model: torch.nn.Module, args):
    if args.disable_attention_fastpath or args.disable_ffn_fastpath:
        for module in model.modules():
            if args.disable_attention_fastpath:
                if hasattr(module, "enable_cpu_fastpath_attention"):
                    module.enable_cpu_fastpath_attention = False
                if hasattr(module, "enable_cpu_fastpath"):
                    module.enable_cpu_fastpath = False
            if args.disable_ffn_fastpath:
                if hasattr(module, "enable_cpu_fastpath_ffn"):
                    module.enable_cpu_fastpath_ffn = False
                if hasattr(module, "enable_cpu_fastpath_fc1"):
                    module.enable_cpu_fastpath_fc1 = False
                if hasattr(module, "enable_cpu_fastpath_fc2"):
                    module.enable_cpu_fastpath_fc2 = False


def benchmark(model: torch.nn.Module, tokens: torch.Tensor, warmup: int, iters: int, repr_only: bool = False, disable_pooled_path: bool = False):
    latencies = []
    def run_once():
        if repr_only:
            if disable_pooled_path:
                return _manual_mean_pool_from_repr(model, tokens)
            return model(tokens, repr_layers=[], need_head_weights=False, return_logits=False, return_mean_embedding=True)
        return model(tokens)
    with torch.inference_mode():
        for _ in range(warmup):
            run_once()
        for _ in range(iters):
            t0 = time.perf_counter()
            run_once()
            latencies.append((time.perf_counter() - t0) * 1000.0)
    median_ms = statistics.median(latencies)
    tokens_per_sec = tokens.numel() / (median_ms / 1000.0)
    return {"median_ms": median_ms, "tokens_per_sec": tokens_per_sec}


def main():
    args = parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.threads))
    os.environ.setdefault("KMP_AFFINITY", "granularity=fine,compact,1,0")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    prewarm_seq_lens = tuple(args.prewarm_seq_lens)
    if not args.disable_cpu_fastpath and not args.no_auto_prewarm and not prewarm_seq_lens:
        prewarm_seq_lens = tuple(args.seq_lens)

    original_cpp_context_min_batch = cpu_fastpath._CPP_CONTEXT_MIN_BATCH
    original_get_pack_op = cpu_fastpath._get_pack_op
    if args.disable_native_contexts:
        cpu_fastpath._CPP_CONTEXT_MIN_BATCH = 1 << 60
    if args.disable_packed_weights:
        cpu_fastpath._get_pack_op = lambda: None
    cpu_fastpath.clear_linear_pack_cache()

    model = optimize_for_cpu_inference(
        build_model(args.pretrained_model),
        CPUInferenceConfig(
            fastpath=not args.disable_cpu_fastpath,
            threads=args.threads,
            interop_threads=None,
            prewarm_seq_lens=prewarm_seq_lens,
            batch_size=1,
            precision=args.precision,
            keep_last_layers_fp32=args.keep_last_layers_fp32,
            quantize_lm_head=args.quantize_lm_head,
            quantize_first_n_layers=args.quantize_first_n_layers,
            quantize_fc1=not args.no_quantize_fc1,
            quantize_fc2=not args.no_quantize_fc2,
            quantize_attention_projections=args.quantize_attention_proj,
        ),
    )
    apply_ablation_flags(model, args)
    compile_first_ms = {}
    compile_settle_ms = {}
    first_run_ms = {}
    if args.compile:
        model = torch.compile(model)

    results = {}
    for seq_len in args.seq_lens:
        tokens = torch.randint(4, 30, (1, seq_len), dtype=torch.long)
        if args.report_first_run:
            with torch.inference_mode():
                t0 = time.perf_counter()
                if args.repr_only:
                    if args.disable_pooled_path:
                        _manual_mean_pool_from_repr(model, tokens)
                    else:
                        model(tokens, repr_layers=[], need_head_weights=False, return_logits=False, return_mean_embedding=True)
                else:
                    model(tokens)
                first_run_ms[seq_len] = (time.perf_counter() - t0) * 1000.0
        if args.compile:
            with torch.inference_mode():
                t0 = time.perf_counter()
                model(tokens)
                compile_first_ms[seq_len] = (time.perf_counter() - t0) * 1000.0
                settle = []
                for _ in range(args.compile_settle_iters):
                    t0 = time.perf_counter()
                    model(tokens)
                    settle.append((time.perf_counter() - t0) * 1000.0)
                compile_settle_ms[seq_len] = settle
        results[seq_len] = benchmark(
            model,
            tokens,
            args.warmup,
            args.iters,
            repr_only=args.repr_only,
            disable_pooled_path=args.disable_pooled_path,
        )

    cpu_fastpath._CPP_CONTEXT_MIN_BATCH = original_cpp_context_min_batch
    cpu_fastpath._get_pack_op = original_get_pack_op
    cpu_fastpath.clear_linear_pack_cache()

    print(
        json.dumps(
            {
                "threads": args.threads,
                "compile": args.compile,
                "compile_first_ms": compile_first_ms,
                "compile_settle_iters": args.compile_settle_iters,
                "compile_settle_ms": compile_settle_ms,
                "first_run_ms": first_run_ms,
                "cpu_fastpath": not args.disable_cpu_fastpath,
                "precision": args.precision,
                "keep_last_layers_fp32": args.keep_last_layers_fp32,
                "quantize_lm_head": args.quantize_lm_head,
                "quantize_first_n_layers": args.quantize_first_n_layers,
                "quantize_fc1": not args.no_quantize_fc1,
                "quantize_fc2": not args.no_quantize_fc2,
                "quantize_attention_projections": args.quantize_attention_proj,
                "pretrained_model": args.pretrained_model or None,
                "repr_only": args.repr_only,
                "disable_pooled_path": args.disable_pooled_path,
                "disable_packed_weights": args.disable_packed_weights,
                "disable_native_contexts": args.disable_native_contexts,
                "disable_attention_fastpath": args.disable_attention_fastpath,
                "disable_ffn_fastpath": args.disable_ffn_fastpath,
                "prewarm_seq_lens": list(prewarm_seq_lens),
                "results": results,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
