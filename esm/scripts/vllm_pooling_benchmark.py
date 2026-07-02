import argparse
import csv
import json
import os
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark vLLM pooling on local ESM HF export.")
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("ACCESM_VLLM_MODEL", "hf_export/esm2_t33_650M_UR50D"),
        help="Local HF-compatible ESM directory.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="examples/lm-design/paper-data/data.csv",
    )
    parser.add_argument("--sequence-col", type=str, default="Sequence")
    parser.add_argument("--id-col", type=str, default="Design ID")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--sort-by-length", action="store_true")
    return parser.parse_args()


def load_sequences(path: str, sequence_col: str, id_col: str):
    path_obj = Path(path)
    if path_obj.suffix.lower() in {".fa", ".fasta"}:
        records = []
        label = None
        seq_chunks = []
        with path_obj.open() as handle:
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

    records = []
    with path_obj.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            seq = row.get(sequence_col)
            if seq:
                records.append((row.get(id_col, str(len(records))), seq))
    return records


def repeat_records(records, repeat: int):
    if repeat <= 1:
        return records
    repeated = []
    for replica in range(repeat):
        for label, seq in records:
            repeated.append((f"{label}__rep{replica}", seq))
    return repeated


def main():
    args = parse_args()

    from vllm import LLM

    records = repeat_records(load_sequences(args.input, args.sequence_col, args.id_col), args.repeat)
    if args.sort_by_length:
        records = sorted(records, key=lambda item: len(item[1]))

    llm = LLM(model=args.model, runner="pooling", enforce_eager=True)

    total_tokens = 0
    t0 = time.perf_counter()
    for start in range(0, len(records), args.batch_size):
        batch = records[start : start + args.batch_size]
        prompts = [seq for _, seq in batch]
        total_tokens += sum(len(seq) for seq in prompts)
        llm.encode(prompts, pooling_task="embed", use_tqdm=False)
    total_s = time.perf_counter() - t0

    print(
        json.dumps(
            {
                "model": args.model,
                "input": args.input,
                "batch_size": args.batch_size,
                "repeat": args.repeat,
                "sort_by_length": args.sort_by_length,
                "num_sequences": len(records),
                "sequences_per_second": len(records) / total_s,
                "tokens_per_second": total_tokens / total_s,
                "total_seconds": total_s,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
