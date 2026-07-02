import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import csv
import json
import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence

import torch

import esm


def parse_args():
    parser = argparse.ArgumentParser(description="Downstream regression and retrieval fidelity harness.")
    parser.add_argument("--model", type=str, default="esm2_t33_650M_UR50D")
    parser.add_argument(
        "--csv",
        type=str,
        default="examples/lm-design/paper-data/data.csv",
        help="CSV with sequence column and downstream targets.",
    )
    parser.add_argument("--sequence-col", type=str, default="Sequence")
    parser.add_argument("--id-col", type=str, default="Design ID")
    parser.add_argument("--retrieval-label-col", type=str, default="Target ID")
    parser.add_argument(
        "--regression-cols",
        type=str,
        nargs="+",
        default=["Total Yield", "yield_per_Leq", "AlphaFold RMSD", "AlphaFold pLDDT"],
    )
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--profiles",
        type=str,
        nargs="+",
        default=["fp32", "auto", "dynamic_int8_ffn:keep_last=0"],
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


def load_records(path: str, sequence_col: str) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader if row.get(sequence_col)]
    return rows


def _to_float(value: str):
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def build_model(model_name: str, profile: dict, threads: int, seq_len_hint: int, batch_size: int):
    model, alphabet = getattr(esm.pretrained, model_name)()
    model = esm.optimize_for_cpu_inference(
        model,
        esm.CPUInferenceConfig(
            fastpath=True,
            threads=threads,
            interop_threads=None,
            prewarm_seq_lens=(seq_len_hint,),
            batch_size=batch_size,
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


def compute_mean_embeddings(model, alphabet, records: Sequence[Dict[str, str]], seq_col: str, id_col: str, batch_size: int):
    batch_converter = alphabet.get_batch_converter()
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            items = [(row[id_col], row[seq_col]) for row in batch]
            _, _, tokens = batch_converter(items)
            out = model(tokens, repr_layers=[], need_head_weights=False, return_logits=False, return_mean_embedding=True)
            embeddings.extend(out["mean_representations"])
    return torch.stack(embeddings, dim=0)


def pairwise_cosine(embeddings: torch.Tensor) -> torch.Tensor:
    normalized = torch.nn.functional.normalize(embeddings, dim=-1)
    return normalized @ normalized.T


def topk_neighbor_overlap(ref_sim: torch.Tensor, other_sim: torch.Tensor, topk: int) -> float:
    overlaps = []
    for i in range(ref_sim.size(0)):
        ref_idx = torch.topk(ref_sim[i], k=min(topk + 1, ref_sim.size(0))).indices.tolist()
        other_idx = torch.topk(other_sim[i], k=min(topk + 1, other_sim.size(0))).indices.tolist()
        ref = [idx for idx in ref_idx if idx != i][:topk]
        other = [idx for idx in other_idx if idx != i][:topk]
        overlaps.append(len(set(ref) & set(other)) / max(1, len(ref)))
    return sum(overlaps) / len(overlaps)


def topk_label_accuracy(sim: torch.Tensor, labels: Sequence[str], topk: int) -> float:
    scores = []
    for i in range(sim.size(0)):
        idx = torch.topk(sim[i], k=min(topk + 1, sim.size(0))).indices.tolist()
        idx = [j for j in idx if j != i][:topk]
        target = labels[i]
        scores.append(float(any(labels[j] == target for j in idx)))
    return sum(scores) / len(scores)


def pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x - x.mean()
    y = y - y.mean()
    denom = x.norm() * y.norm()
    if float(denom) == 0.0:
        return 0.0
    return float((x @ y) / denom)


def fit_ridge(X: torch.Tensor, y: torch.Tensor, l2: float = 1.0):
    x_mean = X.mean(0, keepdim=True)
    y_mean = y.mean(0, keepdim=True)
    Xc = X - x_mean
    yc = y - y_mean
    eye = torch.eye(Xc.size(1), dtype=X.dtype)
    w = torch.linalg.solve(Xc.T @ Xc + l2 * eye, Xc.T @ yc)
    b = y_mean - x_mean @ w
    return w, b


def predict_ridge(X: torch.Tensor, w: torch.Tensor, b: torch.Tensor):
    return X @ w + b


def kfold_indices(num_items: int, folds: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(num_items, generator=g).tolist()
    fold_sizes = [num_items // folds] * folds
    for i in range(num_items % folds):
        fold_sizes[i] += 1
    offset = 0
    indices = []
    for fold_size in fold_sizes:
        test = perm[offset : offset + fold_size]
        train = perm[:offset] + perm[offset + fold_size :]
        indices.append((train, test))
        offset += fold_size
    return indices


def evaluate_regression(ref_embeddings, other_embeddings, rows, target_col: str, folds: int, seed: int):
    pairs = []
    for idx, row in enumerate(rows):
        value = _to_float(row.get(target_col))
        if value is not None:
            pairs.append((idx, value))
    if len(pairs) < max(8, folds):
        return None

    ids = [idx for idx, _ in pairs]
    y = torch.tensor([[value] for _, value in pairs], dtype=torch.float32)
    X_ref = ref_embeddings[ids].float()
    X_other = other_embeddings[ids].float()

    rmse_ref, rmse_other, pearson_ref, pearson_other, drift = [], [], [], [], []
    for train_idx, test_idx in kfold_indices(len(ids), folds, seed):
        X_train = X_ref[train_idx]
        y_train = y[train_idx]
        w, b = fit_ridge(X_train, y_train, l2=1.0)

        ref_pred = predict_ridge(X_ref[test_idx], w, b).squeeze(-1)
        other_pred = predict_ridge(X_other[test_idx], w, b).squeeze(-1)
        y_test = y[test_idx].squeeze(-1)

        rmse_ref.append(float(torch.sqrt(torch.mean((ref_pred - y_test) ** 2))))
        rmse_other.append(float(torch.sqrt(torch.mean((other_pred - y_test) ** 2))))
        pearson_ref.append(pearson_corr(ref_pred, y_test))
        pearson_other.append(pearson_corr(other_pred, y_test))
        drift.append(float(torch.mean(torch.abs(ref_pred - other_pred))))

    return {
        "target": target_col,
        "num_examples": len(ids),
        "baseline_rmse": sum(rmse_ref) / len(rmse_ref),
        "approx_rmse": sum(rmse_other) / len(rmse_other),
        "baseline_pearson": sum(pearson_ref) / len(pearson_ref),
        "approx_pearson": sum(pearson_other) / len(pearson_other),
        "prediction_drift_mae": sum(drift) / len(drift),
    }


def main():
    args = parse_args()
    rows = load_records(args.csv, args.sequence_col)
    seq_len_hint = max(len(row[args.sequence_col]) for row in rows)
    labels = [row[args.retrieval_label_col] for row in rows]
    label_counts = Counter(labels)

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    baseline_profile = parse_profile("fp32")
    base_model, alphabet = build_model(args.model, baseline_profile, args.threads, seq_len_hint, args.batch_size)
    ref_embeddings = compute_mean_embeddings(base_model, alphabet, rows, args.sequence_col, args.id_col, args.batch_size)
    ref_sim = pairwise_cosine(ref_embeddings)

    results = []
    for spec in args.profiles:
        profile = parse_profile(spec)
        model, alphabet = build_model(args.model, profile, args.threads, seq_len_hint, args.batch_size)
        embeddings = compute_mean_embeddings(model, alphabet, rows, args.sequence_col, args.id_col, args.batch_size)
        sim = pairwise_cosine(embeddings)

        regression = []
        for target_col in args.regression_cols:
            metrics = evaluate_regression(ref_embeddings, embeddings, rows, target_col, args.folds, args.seed)
            if metrics is not None:
                regression.append(metrics)

        result = {
            "profile": profile,
            "num_sequences": len(rows),
            "seq_len_hint": seq_len_hint,
            "retrieval_label_col": args.retrieval_label_col,
            "num_labels_with_duplicates": sum(1 for count in label_counts.values() if count > 1),
            "embedding_cosine": torch.nn.functional.cosine_similarity(
                ref_embeddings.flatten(), embeddings.flatten(), dim=0
            ).item(),
            "embedding_max_abs": (ref_embeddings - embeddings).abs().max().item(),
            "embedding_mean_abs": (ref_embeddings - embeddings).abs().mean().item(),
            "pairwise_cosine_mean_abs": (ref_sim - sim).abs().mean().item(),
            "top1_label_acc": topk_label_accuracy(sim, labels, topk=1),
            "top3_label_acc": topk_label_accuracy(sim, labels, topk=args.topk),
            "topk_neighbor_overlap": topk_neighbor_overlap(ref_sim, sim, args.topk),
            "regression": regression,
        }
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)

    print(json.dumps({"csv": args.csv, "results": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
