"""Convenience runtime for AccESM pooled ESM-2 embeddings."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, List, Literal, Optional, Sequence, Tuple

import torch

import esm
from esm.packed_runtime import (
    enable_segment_reset_rope,
    pack_token_batch,
    packed_mean_representations,
    prewarm_packed_totals as prewarm_packed_total_cache,
)

Record = Tuple[str, str]
IndexedRecord = Tuple[int, str, str]
Scheduler = Literal["arrival", "sorted", "end_to_end", "windowed"]


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime settings for CPU pooled embedding inference."""

    model_name: str = "esm2_t33_650M_UR50D"
    batch_size: int = 8
    scheduler: Scheduler = "windowed"
    window_size: int = 32
    threads: Optional[int] = 20
    interop_threads: Optional[int] = 1
    precision: str = "fp32"
    use_packed: bool = True
    prewarm_packed_totals: bool = True
    packed_bucket_step: int = 0


def _as_records(records: Iterable[Record]) -> List[Record]:
    out = [(str(label), str(sequence)) for label, sequence in records]
    if not out:
        raise ValueError("records must contain at least one (label, sequence) pair")
    for label, sequence in out:
        if not sequence:
            raise ValueError(f"record {label!r} has an empty sequence")
    return out


def _arrival_batches(records: Sequence[IndexedRecord], batch_size: int) -> List[List[IndexedRecord]]:
    return [list(records[i : i + batch_size]) for i in range(0, len(records), batch_size)]


def _sorted_batches(records: Sequence[IndexedRecord], batch_size: int) -> List[List[IndexedRecord]]:
    ordered = sorted(records, key=lambda item: len(item[2]))
    return _arrival_batches(ordered, batch_size)


def _windowed_batches(
    records: Sequence[IndexedRecord],
    batch_size: int,
    window_size: int,
) -> List[List[IndexedRecord]]:
    pending = list(records)
    batches: List[List[IndexedRecord]] = []
    while pending:
        window = pending[:window_size]
        if len(window) <= batch_size:
            batches.append(window)
            del pending[: len(window)]
            continue

        best_start = 0
        best_span: Optional[int] = None
        lengths = [len(sequence) for _, _, sequence in window]
        for start in range(0, len(window) - batch_size + 1):
            chunk = lengths[start : start + batch_size]
            span = max(chunk) - min(chunk)
            if best_span is None or span < best_span:
                best_span = span
                best_start = start

        best_end = best_start + batch_size
        batches.append(window[best_start:best_end])
        del pending[best_start:best_end]
    return batches


def _make_batches(
    records: Sequence[Record],
    scheduler: Scheduler,
    batch_size: int,
    window_size: int,
) -> List[List[IndexedRecord]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if window_size < batch_size:
        raise ValueError("window_size must be greater than or equal to batch_size")

    indexed = [(idx, label, sequence) for idx, (label, sequence) in enumerate(records)]
    if scheduler == "arrival":
        return _arrival_batches(indexed, batch_size)
    if scheduler in {"sorted", "end_to_end"}:
        return _sorted_batches(indexed, batch_size)
    if scheduler == "windowed":
        return _windowed_batches(indexed, batch_size, window_size)
    raise ValueError(f"unsupported scheduler: {scheduler}")


def _planned_bucket_sizes(
    batches: Sequence[Sequence[IndexedRecord]],
    batch_converter,
    padding_idx: int,
    bucket_step: int,
) -> Optional[Tuple[int, ...]]:
    if bucket_step <= 0:
        return None

    totals = []
    for batch in batches:
        simple_batch = [(label, sequence) for _, label, sequence in batch]
        _, _, tokens = batch_converter(simple_batch)
        lengths = tokens.ne(padding_idx).sum(-1).tolist()
        totals.append(int(sum(lengths)))

    return tuple(
        sorted({((total + bucket_step - 1) // bucket_step) * bucket_step for total in totals})
    )


def optimize_model(model: torch.nn.Module, config: Optional[RuntimeConfig] = None) -> torch.nn.Module:
    """Enable AccESM CPU fast paths on an ESM model."""

    config = config or RuntimeConfig()
    model = esm.optimize_for_cpu_inference(
        model,
        esm.CPUInferenceConfig(
            fastpath=True,
            threads=config.threads,
            interop_threads=config.interop_threads,
            prewarm_seq_lens=(),
            batch_size=config.batch_size,
            precision=config.precision,
        ),
    )
    if config.use_packed:
        enable_segment_reset_rope(model)
    return model.eval()


class AccESMRuntime:
    """High-level CPU runtime for mean pooled ESM-2 embeddings."""

    def __init__(self, model: torch.nn.Module, alphabet, config: Optional[RuntimeConfig] = None):
        self.config = config or RuntimeConfig()
        self.model = optimize_model(model, self.config)
        self.alphabet = alphabet
        self.batch_converter = alphabet.get_batch_converter()

    @classmethod
    def from_pretrained(
        cls,
        model_name: Optional[str] = None,
        config: Optional[RuntimeConfig] = None,
    ) -> "AccESMRuntime":
        config = config or RuntimeConfig()
        model_name = model_name or config.model_name
        model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
        if model_name != config.model_name:
            config = replace(config, model_name=model_name)
        return cls(model, alphabet, config)

    def embed(self, records: Iterable[Record]) -> torch.Tensor:
        """Return mean pooled embeddings in the same order as ``records``."""

        records_list = _as_records(records)
        batches = _make_batches(
            records_list,
            self.config.scheduler,
            self.config.batch_size,
            self.config.window_size,
        )
        outputs: List[Optional[torch.Tensor]] = [None] * len(records_list)

        bucket_sizes = None
        if self.config.use_packed:
            bucket_sizes = _planned_bucket_sizes(
                batches,
                self.batch_converter,
                self.model.padding_idx,
                self.config.packed_bucket_step,
            )
            if self.config.prewarm_packed_totals:
                planned_totals = []
                for batch in batches:
                    simple_batch = [(label, sequence) for _, label, sequence in batch]
                    _, _, tokens = self.batch_converter(simple_batch)
                    packed = pack_token_batch(
                        tokens,
                        self.model.padding_idx,
                        bucket_sizes=bucket_sizes,
                    )
                    planned_totals.append(int(packed.target_total_tokens))
                prewarm_packed_total_cache(self.model, planned_totals, batch_size=1)

        with torch.inference_mode():
            for batch in batches:
                simple_batch = [(label, sequence) for _, label, sequence in batch]
                _, _, tokens = self.batch_converter(simple_batch)
                if self.config.use_packed:
                    packed = pack_token_batch(
                        tokens,
                        self.model.padding_idx,
                        bucket_sizes=bucket_sizes,
                    )
                    batch_embeddings = packed_mean_representations(self.model, packed)
                else:
                    batch_embeddings = self.model(
                        tokens,
                        repr_layers=[],
                        need_head_weights=False,
                        return_logits=False,
                        return_mean_embedding=True,
                    )["mean_representations"]

                for row, (original_idx, _, _) in enumerate(batch):
                    outputs[original_idx] = batch_embeddings[row].detach().cpu()

        missing = [idx for idx, embedding in enumerate(outputs) if embedding is None]
        if missing:
            raise RuntimeError(f"missing embeddings for record indices: {missing}")
        return torch.stack([embedding for embedding in outputs if embedding is not None], dim=0)

    def embed_sequences(
        self,
        sequences: Iterable[str],
        labels: Optional[Iterable[str]] = None,
    ) -> torch.Tensor:
        sequence_list = list(sequences)
        if labels is None:
            label_list = [f"seq_{idx}" for idx in range(len(sequence_list))]
        else:
            label_list = list(labels)
        if len(label_list) != len(sequence_list):
            raise ValueError("labels and sequences must have the same length")
        return self.embed(zip(label_list, sequence_list))
