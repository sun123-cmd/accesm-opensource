from collections import OrderedDict
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

_LINEAR_PACK_CACHE: "OrderedDict[tuple, Tensor]" = OrderedDict()
_LINEAR_CONTEXT_CACHE: "OrderedDict[tuple, object]" = OrderedDict()
_MAX_LINEAR_PACK_CACHE = 256
_CPP_CONTEXT_MIN_BATCH = 1024

try:
    from . import _cpu_kernels
except ImportError:
    _cpu_kernels = None


def is_torch_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "is_compiling"):
        if compiler.is_compiling():
            return True

    dynamo = getattr(torch, "_dynamo", None)
    return bool(dynamo is not None and dynamo.is_compiling())


def _get_pack_op():
    return getattr(torch.ops.mkldnn, "_reorder_linear_weight", None)


def _tensor_version(tensor: Tensor):
    try:
        return tensor._version
    except RuntimeError:
        return None


def _pack_cache_key(weight: Tensor, batch_size: int):
    return (
        weight.data_ptr(),
        _tensor_version(weight),
        weight.dtype,
        weight.device,
        tuple(weight.shape),
        int(batch_size),
    )


def _context_cache_key(weight: Tensor, bias: Optional[Tensor], batch_size: int):
    return _pack_cache_key(weight, batch_size) + (
        None if bias is None else bias.data_ptr(),
        None if bias is None else _tensor_version(bias),
    )


def _get_packed_linear_weight(weight: Tensor, batch_size: int) -> Optional[Tensor]:
    pack_op = _get_pack_op()
    if pack_op is None:
        return None

    key = _pack_cache_key(weight, batch_size)
    cached = _LINEAR_PACK_CACHE.get(key)
    if cached is not None:
        _LINEAR_PACK_CACHE.move_to_end(key)
        return cached

    packed = pack_op(weight, int(batch_size))
    _LINEAR_PACK_CACHE[key] = packed
    if len(_LINEAR_PACK_CACHE) > _MAX_LINEAR_PACK_CACHE:
        _LINEAR_PACK_CACHE.popitem(last=False)
    return packed


def _get_packed_linear_context(
    weight: Tensor,
    bias: Optional[Tensor],
    batch_size: int,
):
    if _cpu_kernels is None or batch_size < _CPP_CONTEXT_MIN_BATCH:
        return None

    key = _context_cache_key(weight, bias, batch_size)
    cached = _LINEAR_CONTEXT_CACHE.get(key)
    if cached is not None:
        _LINEAR_CONTEXT_CACHE.move_to_end(key)
        return cached

    ctx = _cpu_kernels.PackedLinearContext(weight, bias, int(batch_size))
    _LINEAR_CONTEXT_CACHE[key] = ctx
    if len(_LINEAR_CONTEXT_CACHE) > _MAX_LINEAR_PACK_CACHE:
        _LINEAR_CONTEXT_CACHE.popitem(last=False)
    return ctx


def prepack_linear_weight(weight: Tensor, batch_size: int) -> Optional[Tensor]:
    return _get_packed_linear_weight(weight, batch_size)


def make_packed_linear_context(
    weight: Tensor,
    bias: Optional[Tensor],
    batch_size: int,
):
    return _get_packed_linear_context(weight, bias, batch_size)


def clear_linear_pack_cache():
    _LINEAR_PACK_CACHE.clear()
    _LINEAR_CONTEXT_CACHE.clear()


def mean_pool_embeddings(x: Tensor, tokens: Tensor, padding_idx: int) -> Tensor:
    if (
        _cpu_kernels is not None
        and x.device.type == "cpu"
        and tokens.device.type == "cpu"
        and x.dim() == 3
        and tokens.dim() == 2
        and x.size(0) == tokens.size(0)
        and x.size(1) == tokens.size(1)
        and x.dtype in (torch.float32, torch.float64)
        and tokens.dtype == torch.long
        and not torch.is_grad_enabled()
    ):
        return _cpu_kernels.mean_pool_embeddings(x, tokens, int(padding_idx))

    src_lengths = tokens.ne(padding_idx).sum(-1)
    positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
    mean_mask = (positions > 0) & (positions < (src_lengths.unsqueeze(1) - 1))
    mean_mask = mean_mask.to(x.dtype)
    denom = mean_mask.sum(1, keepdim=True).clamp_min(1.0)
    return (x * mean_mask.unsqueeze(-1)).sum(1) / denom


def _can_use_cpu_linear_fastpath(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    *,
    training: bool,
    enabled: bool,
) -> bool:
    return (
        enabled
        and x.device.type == "cpu"
        and x.dtype == torch.float32
        and weight.device.type == "cpu"
        and weight.dtype == torch.float32
        and (bias is None or (bias.device.type == "cpu" and bias.dtype == torch.float32))
        and not training
        and not torch.is_grad_enabled()
        and not torch.jit.is_scripting()
        and not is_torch_compiling()
    )


def linear_pointwise(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    *,
    training: bool,
    enabled: bool,
) -> Tensor:
    if not _can_use_cpu_linear_fastpath(
        x,
        weight,
        bias,
        training=training,
        enabled=enabled,
    ):
        return F.linear(x, weight, bias)

    output_shape = (*x.shape[:-1], weight.size(0))
    x_2d = x.reshape(-1, x.shape[-1])
    ctx = _get_packed_linear_context(weight, bias, x_2d.size(0))
    if ctx is not None:
        return ctx.linear(x)
    packed_weight = _get_packed_linear_weight(weight, x_2d.size(0))
    y = torch.ops.mkldnn._linear_pointwise(
        x_2d,
        packed_weight if packed_weight is not None else weight,
        bias,
        "none",
        [],
        "" if packed_weight is not None else None,
    )
    return y.view(output_shape)


def linear_gelu(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    *,
    training: bool,
    enabled: bool,
) -> Tensor:
    if not _can_use_cpu_linear_fastpath(
        x,
        weight,
        bias,
        training=training,
        enabled=enabled,
    ):
        return F.gelu(F.linear(x, weight, bias))

    output_shape = (*x.shape[:-1], weight.size(0))
    x_2d = x.reshape(-1, x.shape[-1])
    ctx = _get_packed_linear_context(weight, bias, x_2d.size(0))
    if ctx is not None:
        return ctx.linear_gelu(x)
    packed_weight = _get_packed_linear_weight(weight, x_2d.size(0))
    y = torch.ops.mkldnn._linear_pointwise(
        x_2d,
        packed_weight if packed_weight is not None else weight,
        bias,
        "gelu",
        [],
        "none",
    )
    return y.view(output_shape)


def linear_add(
    x: Tensor,
    other: Tensor,
    weight: Tensor,
    bias: Optional[Tensor],
    *,
    training: bool,
    enabled: bool,
) -> Tensor:
    if not (
        _can_use_cpu_linear_fastpath(
            x,
            weight,
            bias,
            training=training,
            enabled=enabled,
        )
        and other.device.type == "cpu"
        and other.dtype == torch.float32
        and other.shape[:-1] == x.shape[:-1]
        and other.shape[-1] == weight.size(0)
    ):
        return F.linear(x, weight, bias) + other

    x_2d = x.reshape(-1, x.shape[-1])
    other_2d = other.reshape(-1, other.shape[-1])
    ctx = _get_packed_linear_context(weight, bias, x_2d.size(0))
    if ctx is not None:
        return ctx.linear_add(x, other)
    packed_weight = _get_packed_linear_weight(weight, x_2d.size(0))
    y = torch.ops.mkldnn._linear_pointwise.binary(
        x_2d,
        other_2d,
        packed_weight if packed_weight is not None else weight,
        bias,
        "add",
    )
    return y.view_as(other)
