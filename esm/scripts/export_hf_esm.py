import argparse
from pathlib import Path

import esm
import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Export fair-esm checkpoints to a HF-compatible local ESM directory.")
    parser.add_argument("--model", type=str, default="esm2_t33_650M_UR50D")
    parser.add_argument("--output", type=str, required=True)
    return parser.parse_args()


def build_config(model, alphabet):
    from transformers import EsmConfig
    from transformers.models.esm.configuration_esm import EsmFoldConfig

    config = EsmConfig(
        vocab_size=len(alphabet),
        mask_token_id=model.mask_idx,
        pad_token_id=model.padding_idx,
        hidden_size=model.embed_dim,
        num_hidden_layers=model.num_layers,
        num_attention_heads=model.attention_heads,
        intermediate_size=4 * model.embed_dim,
        max_position_embeddings=1026,
        emb_layer_norm_before=False,
        token_dropout=model.token_dropout,
        position_embedding_type="rotary",
        hidden_act="gelu",
    )
    config.architectures = ["EsmModel"]
    config.is_decoder = False
    config.esmfold_config = EsmFoldConfig()
    return config


def map_state_dict(fair_state, root_prefix: str):
    mapped = {}
    for key, value in fair_state.items():
        if key == "embed_tokens.weight":
            mapped[root_prefix + "embeddings.word_embeddings.weight"] = value
            continue
        if key.startswith("layers."):
            parts = key.split(".")
            layer_idx = parts[1]
            suffix = ".".join(parts[2:])
            base = f"{root_prefix}encoder.layer.{layer_idx}."
            replacements = {
                "self_attn.q_proj": "attention.self.query",
                "self_attn.k_proj": "attention.self.key",
                "self_attn.v_proj": "attention.self.value",
                "self_attn.out_proj": "attention.output.dense",
                "self_attn.rot_emb": "attention.self.rotary_embeddings",
                "self_attn_layer_norm": "attention.LayerNorm",
                "fc1": "intermediate.dense",
                "fc2": "output.dense",
                "final_layer_norm": "LayerNorm",
            }
            for src, dst in replacements.items():
                if suffix.startswith(src):
                    mapped[base + suffix.replace(src, dst, 1)] = value
                    break
            else:
                raise KeyError(f"Unhandled transformer key: {key}")
            continue
        if key.startswith("emb_layer_norm_after."):
            mapped[root_prefix + "encoder." + key] = value
            continue
        if key.startswith("contact_head."):
            continue
            continue
        if key.startswith("lm_head."):
            continue
            continue
        raise KeyError(f"Unhandled key: {key}")
    return mapped


def export_tokenizer(alphabet, output_dir: Path):
    from transformers import EsmTokenizer

    vocab_path = output_dir / "vocab.txt"
    with vocab_path.open("w") as f:
        for token in alphabet.all_toks:
            f.write(token + "\n")

    tokenizer = EsmTokenizer(
        vocab_file=str(vocab_path),
        unk_token=alphabet.all_toks[alphabet.unk_idx],
        cls_token=alphabet.all_toks[alphabet.cls_idx],
        pad_token=alphabet.all_toks[alphabet.padding_idx],
        mask_token=alphabet.all_toks[alphabet.mask_idx],
        eos_token=alphabet.all_toks[alphabet.eos_idx],
    )
    tokenizer.save_pretrained(output_dir)


def main():
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, alphabet = getattr(esm.pretrained, args.model)()
    model.eval()

    from transformers import EsmModel

    config = build_config(model, alphabet)
    hf_model = EsmModel(config)
    missing, unexpected = hf_model.load_state_dict(
        map_state_dict(model.state_dict(), root_prefix=""),
        strict=False,
    )
    if missing:
        print("Missing keys:", missing)
    if unexpected:
        print("Unexpected keys:", unexpected)
    hf_model.save_pretrained(output_dir, safe_serialization=False)
    export_tokenizer(alphabet, output_dir)
    print(output_dir)


if __name__ == "__main__":
    main()
