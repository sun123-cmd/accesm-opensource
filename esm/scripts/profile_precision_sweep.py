import argparse
import copy
import json
import statistics
import time

import torch

import esm


def parse_args():
    parser = argparse.ArgumentParser(description="Sweep CPU precision profiles for ESM.")
    parser.add_argument("--model", type=str, default="esm2_t33_650M_UR50D")
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument(
        "--profiles",
        type=str,
        nargs="+",
        default=[
            "fp32",
            "dynamic_int8_ffn:keep_last=0",
            "dynamic_int8_ffn:keep_last=4",
            "dynamic_int8_ffn:keep_last=8",
            "dynamic_int8_ffn:keep_last=0:first_n=8",
            "dynamic_int8_ffn:keep_last=0:first_n=16",
            "dynamic_int8_ffn:keep_last=4:first_n=16",
            "dynamic_int8_ffn:keep_last=0:first_n=16:fc1=1:fc2=0",
            "dynamic_int8_ffn:keep_last=0:first_n=16:fc1=0:fc2=1",
            "dynamic_int8_ffn:keep_last=0:first_n=4:attn=1",
            "dynamic_int8_ffn:keep_last=0:first_n=8:attn=1",
            "dynamic_int8_ffn:keep_last=4:quantize_lm_head=1",
        ],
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


def benchmark(model, tokens, warmup, iters):
    with torch.inference_mode():
        for _ in range(warmup):
            model(tokens)
        xs = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(tokens)
            xs.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(xs)


def main():
    args = parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    base_model, _ = getattr(esm.pretrained, args.model)()
    base_model.eval()
    base_model = esm.optimize_for_cpu_inference(
        base_model,
        esm.CPUInferenceConfig(
            fastpath=True,
            threads=args.threads,
            interop_threads=None,
            prewarm_seq_lens=tuple(args.seq_lens),
            precision="fp32",
        ),
    )

    profiles = [parse_profile(spec) for spec in args.profiles]
    output = []

    for seq_len in args.seq_lens:
        tokens = torch.randint(4, 30, (1, seq_len), dtype=torch.long)
        with torch.inference_mode():
            ref = base_model(tokens, repr_layers=[33])["representations"][33]
        ref_latency = benchmark(base_model, tokens, args.warmup, args.iters)

        for profile in profiles:
            model, _ = getattr(esm.pretrained, args.model)()
            model.eval()
            model = esm.optimize_for_cpu_inference(
                model,
                esm.CPUInferenceConfig(
                    fastpath=True,
                    threads=args.threads,
                    interop_threads=None,
                    prewarm_seq_lens=(seq_len,),
                    precision=profile["precision"],
                    keep_last_layers_fp32=profile["keep_last_layers_fp32"],
                    quantize_lm_head=profile["quantize_lm_head"],
                    quantize_first_n_layers=profile["quantize_first_n_layers"],
                    quantize_fc1=profile["quantize_fc1"],
                    quantize_fc2=profile["quantize_fc2"],
                    quantize_attention_projections=profile["quantize_attention_projections"],
                    seq_len_hint=seq_len,
                ),
            )
            with torch.inference_mode():
                out = model(tokens, repr_layers=[33])["representations"][33]
            latency = benchmark(model, tokens, args.warmup, args.iters)
            result = {
                "seq_len": seq_len,
                "profile": profile,
                "latency_ms": latency,
                "speedup_vs_fp32": ref_latency / latency,
                "cosine": torch.nn.functional.cosine_similarity(
                    ref.flatten(), out.flatten(), dim=0
                ).item(),
                "max_abs": (ref - out).abs().max().item(),
                "mean_abs": (ref - out).abs().mean().item(),
            }
            output.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)

    print(json.dumps({"results": output}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
