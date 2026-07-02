from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
import os

import torch
import torch.ao.quantization as aq
import torch.nn as nn


@dataclass(frozen=True)
class CPUInferenceConfig:
    fastpath: bool = True
    threads: Optional[int] = None
    interop_threads: Optional[int] = 1
    affinity: Optional[str] = "granularity=fine,compact,1,0"
    prewarm_seq_lens: Tuple[int, ...] = (256, 512, 1024)
    batch_size: int = 1
    seq_len_hint: Optional[int] = None
    precision: str = "fp32"
    keep_last_layers_fp32: int = 4
    quantize_lm_head: bool = False
    quantize_first_n_layers: Optional[int] = None
    quantize_fc1: bool = True
    quantize_fc2: bool = True
    quantize_attention_projections: bool = False


def set_cpu_fastpath(module: nn.Module, enabled: bool = True) -> nn.Module:
    for submodule in module.modules():
        if hasattr(submodule, "enable_cpu_fastpath"):
            submodule.enable_cpu_fastpath = enabled
        if hasattr(submodule, "enable_cpu_fastpath_attention"):
            submodule.enable_cpu_fastpath_attention = enabled
        if hasattr(submodule, "enable_cpu_fastpath_ffn"):
            submodule.enable_cpu_fastpath_ffn = enabled
        if hasattr(submodule, "enable_cpu_fastpath_fc1"):
            submodule.enable_cpu_fastpath_fc1 = enabled
        if hasattr(submodule, "enable_cpu_fastpath_fc2"):
            submodule.enable_cpu_fastpath_fc2 = enabled
        if hasattr(submodule, "enable_cpu_fastpath_dense"):
            submodule.enable_cpu_fastpath_dense = enabled
        if hasattr(submodule, "enable_cpu_fastpath_out"):
            submodule.enable_cpu_fastpath_out = enabled
    return module


def recommended_cpu_threads(seq_len: int) -> int:
    # Empirical heuristic for the dual-socket Xeon 4316 server.
    if seq_len >= 1024:
        return 24
    return 20


def recommended_cpu_precision(seq_len: int) -> str:
    # Conservative default: exact mode remains the default until the
    # approximate profiles show consistent end-to-end wins with stable fidelity.
    return "fp32"


def recommended_keep_last_layers_fp32(seq_len: int, precision: str) -> int:
    if precision == "dynamic_int8_ffn" and seq_len <= 256:
        return 0
    return 4


def recommended_cpu_config(seq_len: int, batch_size: int = 1) -> CPUInferenceConfig:
    precision = recommended_cpu_precision(seq_len)
    return CPUInferenceConfig(
        fastpath=True,
        threads=recommended_cpu_threads(seq_len),
        interop_threads=None,
        prewarm_seq_lens=(seq_len,),
        batch_size=batch_size,
        seq_len_hint=seq_len,
        precision=precision,
        keep_last_layers_fp32=recommended_keep_last_layers_fp32(seq_len, precision),
    )


def _maybe_set_threads(threads: Optional[int], interop_threads: Optional[int]):
    if threads is not None:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["MKL_NUM_THREADS"] = str(threads)
        torch.set_num_threads(threads)

    if interop_threads is not None:
        try:
            torch.set_num_interop_threads(interop_threads)
        except RuntimeError:
            pass


def prewarm_cpu_inference(
    model: nn.Module,
    seq_lens: Sequence[int] = (256, 512, 1024),
    batch_size: int = 1,
) -> nn.Module:
    if hasattr(model, "prepare_for_cpu_inference"):
        model.prepare_for_cpu_inference(seq_lens=tuple(seq_lens), batch_size=batch_size)
    return model


def _quantize_linear_module(module: nn.Module) -> nn.Module:
    wrapper = nn.Sequential(module)
    quantized = aq.quantize_dynamic(wrapper, {nn.Linear}, dtype=torch.qint8, inplace=False)
    return quantized[0]


def _apply_dynamic_int8_ffn(
    model: nn.Module,
    keep_last_layers_fp32: int,
    quantize_lm_head: bool,
    quantize_first_n_layers: Optional[int],
    quantize_fc1: bool,
    quantize_fc2: bool,
    quantize_attention_projections: bool,
):
    layers = list(getattr(model, "layers", []))
    quantized_upto = max(0, len(layers) - keep_last_layers_fp32)
    if quantize_first_n_layers is not None:
        quantized_upto = min(quantized_upto, quantize_first_n_layers)
    for layer in layers[:quantized_upto]:
        if quantize_attention_projections and hasattr(layer, "self_attn"):
            layer.self_attn.q_proj = _quantize_linear_module(layer.self_attn.q_proj)
            layer.self_attn.k_proj = _quantize_linear_module(layer.self_attn.k_proj)
            layer.self_attn.v_proj = _quantize_linear_module(layer.self_attn.v_proj)
            layer.self_attn.out_proj = _quantize_linear_module(layer.self_attn.out_proj)
            if hasattr(layer, "enable_cpu_fastpath_attention"):
                layer.enable_cpu_fastpath_attention = False
            if hasattr(layer.self_attn, "enable_cpu_fastpath"):
                layer.self_attn.enable_cpu_fastpath = False
        if quantize_fc1 and hasattr(layer, "fc1"):
            layer.fc1 = _quantize_linear_module(layer.fc1)
        if quantize_fc2 and hasattr(layer, "fc2"):
            layer.fc2 = _quantize_linear_module(layer.fc2)
        if hasattr(layer, "enable_cpu_fastpath_ffn") and (quantize_fc1 or quantize_fc2):
            layer.enable_cpu_fastpath_ffn = False
        if hasattr(layer, "enable_cpu_fastpath_fc1") and quantize_fc1:
            layer.enable_cpu_fastpath_fc1 = False
        if hasattr(layer, "enable_cpu_fastpath_fc2") and quantize_fc2:
            layer.enable_cpu_fastpath_fc2 = False
        if hasattr(layer, "enable_cpu_fastpath_attention"):
            layer.enable_cpu_fastpath_attention = not quantize_attention_projections
        if hasattr(layer, "enable_cpu_fastpath"):
            layer.enable_cpu_fastpath = True

    if quantize_lm_head and hasattr(model, "lm_head"):
        model.lm_head.dense = _quantize_linear_module(model.lm_head.dense)
        if hasattr(model.lm_head, "enable_cpu_fastpath_dense"):
            model.lm_head.enable_cpu_fastpath_dense = False
        if hasattr(model.lm_head, "enable_cpu_fastpath_out"):
            model.lm_head.enable_cpu_fastpath_out = True
        if hasattr(model.lm_head, "enable_cpu_fastpath"):
            model.lm_head.enable_cpu_fastpath = True

    return model


def apply_precision_profile(model: nn.Module, config: CPUInferenceConfig) -> nn.Module:
    precision = config.precision
    keep_last_layers_fp32 = config.keep_last_layers_fp32
    if precision == "auto":
        if config.seq_len_hint is None:
            raise ValueError("precision='auto' requires seq_len_hint to be set")
        precision = recommended_cpu_precision(config.seq_len_hint)
        keep_last_layers_fp32 = recommended_keep_last_layers_fp32(config.seq_len_hint, precision)

    if precision == "fp32":
        return model
    if precision == "dynamic_int8_ffn":
        return _apply_dynamic_int8_ffn(
            model,
            keep_last_layers_fp32=keep_last_layers_fp32,
            quantize_lm_head=config.quantize_lm_head,
            quantize_first_n_layers=config.quantize_first_n_layers,
            quantize_fc1=config.quantize_fc1,
            quantize_fc2=config.quantize_fc2,
            quantize_attention_projections=config.quantize_attention_projections,
        )
    if precision == "dynamic_int8_ffn_attn":
        return _apply_dynamic_int8_ffn(
            model,
            keep_last_layers_fp32=keep_last_layers_fp32,
            quantize_lm_head=config.quantize_lm_head,
            quantize_first_n_layers=config.quantize_first_n_layers,
            quantize_fc1=config.quantize_fc1,
            quantize_fc2=config.quantize_fc2,
            quantize_attention_projections=True,
        )
    raise ValueError(f"Unsupported CPU precision profile: {precision}")


def optimize_for_cpu_inference(
    model: nn.Module,
    config: Optional[CPUInferenceConfig] = None,
) -> nn.Module:
    config = config or CPUInferenceConfig()

    if config.affinity:
        os.environ.setdefault("KMP_AFFINITY", config.affinity)

    threads = config.threads
    if threads is None and config.seq_len_hint is not None:
        threads = recommended_cpu_threads(config.seq_len_hint)

    _maybe_set_threads(threads, config.interop_threads)
    set_cpu_fastpath(model, enabled=config.fastpath)
    apply_precision_profile(model, config)
    model.eval()

    if config.fastpath and config.prewarm_seq_lens:
        prewarm_cpu_inference(model, config.prewarm_seq_lens, config.batch_size)

    return model
