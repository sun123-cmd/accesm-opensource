import argparse
import json
from pathlib import Path

import torch

import esm


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate embedding fidelity for CPU inference profiles.")
    parser.add_argument("--model", type=str, default="esm2_t33_650M_UR50D")
    parser.add_argument(
        "--fasta",
        type=str,
        default="examples/data/some_proteins.fasta",
        help="FASTA file used to compare embedding fidelity across profiles.",
    )
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument(
        "--profiles",
        type=str,
        nargs="+",
        default=[
            "fp32",
            "auto",
            "dynamic_int8_ffn:keep_last=0",
        ],
    )
    parser.add_argument("--topk", type=int, default=3)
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


def load_fasta(path: str):
    records = []
    label = None
    seq_chunks = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if label is not None:
                    records.append((label, "".join(seq_chunks)))
                label = line[1:]
                seq_chunks = []
            else:
                seq_chunks.append(line)
    if label is not None:
        records.append((label, "".join(seq_chunks)))
    return records


def compute_mean_embeddings(model, alphabet, records):
    batch_converter = alphabet.get_batch_converter()
    _, _, tokens = batch_converter(records)
    with torch.inference_mode():
        layer_idx = model.num_layers
        out = model(tokens, repr_layers=[layer_idx])
        reps = out["representations"][layer_idx]

    batch_lens = (tokens != alphabet.padding_idx).sum(1)
    mean_embeddings = []
    for i, tokens_len in enumerate(batch_lens):
        mean_embeddings.append(reps[i, 1 : tokens_len - 1].mean(0))
    return torch.stack(mean_embeddings, dim=0)


def pairwise_cosine_matrix(embeddings: torch.Tensor) -> torch.Tensor:
    normalized = torch.nn.functional.normalize(embeddings, dim=-1)
    return normalized @ normalized.T


def topk_neighbor_overlap(ref_sim: torch.Tensor, other_sim: torch.Tensor, topk: int) -> float:
    overlaps = []
    for i in range(ref_sim.size(0)):
        ref_idx = torch.topk(ref_sim[i], k=min(topk + 1, ref_sim.size(0))).indices.tolist()
        other_idx = torch.topk(other_sim[i], k=min(topk + 1, other_sim.size(0))).indices.tolist()
        ref_set = [idx for idx in ref_idx if idx != i][:topk]
        other_set = [idx for idx in other_idx if idx != i][:topk]
        denom = max(1, len(ref_set))
        overlaps.append(len(set(ref_set) & set(other_set)) / denom)
    return sum(overlaps) / len(overlaps)


def build_model(model_name: str, profile: dict, threads: int, seq_len_hint: int):
    model, alphabet = getattr(esm.pretrained, model_name)()
    model = esm.optimize_for_cpu_inference(
        model,
        esm.CPUInferenceConfig(
            fastpath=True,
            threads=threads,
            interop_threads=None,
            prewarm_seq_lens=(seq_len_hint,),
            batch_size=1,
            precision=profile["precision"],
            keep_last_layers_fp32=profile["keep_last_layers_fp32"],
            quantize_lm_head=profile["quantize_lm_head"],
            quantize_first_n_layers=profile["quantize_first_n_layers"],
            quantize_fc1=profile["quantize_fc1"],
            quantize_fc2=profile["quantize_fc2"],
            quantize_attention_projections=profile["quantize_attention_projections"],
            seq_len_hint=seq_len_hint,
        ),
    )
    return model, alphabet


def main():
    args = parse_args()
    records = load_fasta(args.fasta)
    seq_len_hint = max(len(seq) for _, seq in records)

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    baseline_profile = parse_profile("fp32")
    baseline_model, alphabet = build_model(args.model, baseline_profile, args.threads, seq_len_hint)
    ref_embeddings = compute_mean_embeddings(baseline_model, alphabet, records)
    ref_sim = pairwise_cosine_matrix(ref_embeddings)

    results = []
    for spec in args.profiles:
        profile = parse_profile(spec)
        model, alphabet = build_model(args.model, profile, args.threads, seq_len_hint)
        embeddings = compute_mean_embeddings(model, alphabet, records)
        sim = pairwise_cosine_matrix(embeddings)

        flat_ref = ref_embeddings.flatten()
        flat_embeddings = embeddings.flatten()
        result = {
            "profile": profile,
            "num_sequences": len(records),
            "seq_len_hint": seq_len_hint,
            "embedding_cosine": torch.nn.functional.cosine_similarity(
                flat_ref,
                flat_embeddings,
                dim=0,
            ).item(),
            "embedding_max_abs": (ref_embeddings - embeddings).abs().max().item(),
            "embedding_mean_abs": (ref_embeddings - embeddings).abs().mean().item(),
            "pairwise_cosine_mean_abs": (ref_sim - sim).abs().mean().item(),
            "topk_neighbor_overlap": topk_neighbor_overlap(ref_sim, sim, args.topk),
        }
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)

    print(json.dumps({"fasta": str(Path(args.fasta)), "results": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
