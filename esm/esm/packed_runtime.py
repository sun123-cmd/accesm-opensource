from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
from torch import Tensor

try:
    from esm import _cpu_kernels
except ImportError:
    _cpu_kernels = None

try:
    import accesm_ops
except ImportError:
    accesm_ops = None


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_segment_rotary_pos_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


_HAS_FUSED_ROPE = (
    accesm_ops is not None and hasattr(accesm_ops, "fused_apply_rope_qk")
)

_HAS_FUSED_QKV_SPLIT_ROPE = (
    accesm_ops is not None and hasattr(accesm_ops, "fused_qkv_split_rope")
)

import os
# Off by default: benchmarking showed no reliable gain vs the native
# permute+reshape plus fused_rope_qk path (oneDNN / ATen use a blocked SIMD
# transpose for reshape that beats our naive gather). Left in the tree so we
# can A/B it when larger fusion chains are implemented. Enable with
# ``ACCESM_ENABLE_FUSED_QKV_SPLIT_ROPE=1``.
if os.environ.get("ACCESM_ENABLE_FUSED_QKV_SPLIT_ROPE", "0") != "1":
    _HAS_FUSED_QKV_SPLIT_ROPE = False


def _segment_rotary(q: Tensor, k: Tensor, inv_freq: Tensor, position_ids: Tensor) -> Tuple[Tensor, Tensor]:
    # Fast path: single-dispatch C++ kernel covers the packed-runtime case
    # (CPU, FP32, head_dim=64). Eliminates the einsum + cat + 2× chunk/cat/mul
    # fragments that previously showed up as ~5-7% Python eager overhead.
    if (
        _HAS_FUSED_ROPE
        and q.device.type == "cpu"
        and q.dtype is torch.float32
        and k.dtype is torch.float32
        and q.size(-1) == 64
        and not torch.compiler.is_compiling()
    ):
        pos = position_ids.to(device=q.device, dtype=torch.long).contiguous()
        inv_f = inv_freq.to(dtype=torch.float32).contiguous()
        q_out, k_out = torch.ops.accesm.fused_apply_rope_qk(q, k, inv_f, pos)
        return q_out, k_out

    pos = position_ids.to(device=q.device, dtype=inv_freq.dtype)
    freqs = torch.einsum("i,j->ij", pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[None, :, :].to(dtype=q.dtype)
    sin = emb.sin()[None, :, :].to(dtype=q.dtype)
    return _apply_segment_rotary_pos_emb(q, cos, sin), _apply_segment_rotary_pos_emb(k, cos, sin)


_HAS_FUSED_SEGATTN = (
    accesm_ops is not None and hasattr(accesm_ops, "fused_segmented_attention")
)

_HAS_FUSED_SEGATTN_THD = (
    accesm_ops is not None and hasattr(accesm_ops, "fused_segmented_attention_thd")
)


def _segmented_sdpa(q: Tensor, k: Tensor, v: Tensor, segment_ranges: Sequence[Tuple[int, int]]) -> Tensor:
    # Fast path: single C++ dispatch that parallelises over (head × segment)
    # pairs inside one OpenMP region. Covers the overwhelmingly common case
    # (CPU, FP32, head_dim=64, bsz=1) used by the packed runtime.
    if (
        _HAS_FUSED_SEGATTN
        and q.device.type == "cpu"
        and q.dtype is torch.float32
        and q.size(0) == 1
        and q.size(-1) == 64
        and len(segment_ranges) > 0
        and not torch.compiler.is_compiling()
    ):
        offsets_list = [int(segment_ranges[0][0])]
        for start, end in segment_ranges:
            if int(start) != offsets_list[-1]:
                offsets_list = None
                break
            offsets_list.append(int(end))
        if offsets_list is not None:
            q0 = q[0].contiguous()
            k0 = k[0].contiguous()
            v0 = v[0].contiguous()
            offsets = torch.as_tensor(offsets_list, dtype=torch.long)
            out = accesm_ops.fused_segmented_attention(
                q0, k0, v0, offsets, q.size(1), 1.0 / 8.0
            )
            return out.unsqueeze(0)

    if q.device.type == "cpu" and q.size(0) == 1:
        q0 = q[0]
        k0 = k[0]
        v0 = v[0]
        grouped: dict[int, list[tuple[int, int, int]]] = {}
        for idx, (start, end) in enumerate(segment_ranges):
            grouped.setdefault(int(end - start), []).append((idx, start, end))

        ordered: list[Tensor | None] = [None] * len(segment_ranges)
        for seg_len, entries in grouped.items():
            if len(entries) == 1:
                idx, start, end = entries[0]
                out = torch.nn.functional.scaled_dot_product_attention(
                    q[:, :, start:end, :],
                    k[:, :, start:end, :],
                    v[:, :, start:end, :],
                    attn_mask=None,
                    dropout_p=0.0,
                )[0]
                ordered[idx] = out
                continue

            q_stack = torch.stack([q0[:, start:end, :] for _, start, end in entries], dim=0)
            k_stack = torch.stack([k0[:, start:end, :] for _, start, end in entries], dim=0)
            v_stack = torch.stack([v0[:, start:end, :] for _, start, end in entries], dim=0)
            out_stack = torch.nn.functional.scaled_dot_product_attention(
                q_stack,
                k_stack,
                v_stack,
                attn_mask=None,
                dropout_p=0.0,
            )
            for out_idx, (seg_idx, _, _) in enumerate(entries):
                ordered[seg_idx] = out_stack[out_idx]

        return torch.cat([out for out in ordered if out is not None], dim=1).unsqueeze(0)

    outs = []
    for start, end in segment_ranges:
        outs.append(
            torch.nn.functional.scaled_dot_product_attention(
                q[:, :, start:end, :],
                k[:, :, start:end, :],
                v[:, :, start:end, :],
                attn_mask=None,
                dropout_p=0.0,
            )
        )
    return torch.cat(outs, dim=2)


def prewarm_packed_totals(model, totals: Sequence[int], batch_size: int = 1) -> None:
    """Prewarm oneDNN PackedLinearContext caches for every total-token count
    the packed runtime will use.

    The packed runtime calls each transformer layer's linear projections with
    ``total_tokens = target_total_tokens`` (distinct from the request's batch
    size). ``PackedLinearContext`` keys on ``(weight_ptr, total_tokens)``, so a
    fresh total forces a ``_reorder_linear_weight`` for every layer's QKV,
    out_proj, fc1 and fc2 — 132 calls per unique total. Prewarming once covers
    the steady-state lookup path.

    Parameters
    ----------
    model : torch.nn.Module
        An ESM-2 model already optimized via ``esm.optimize_for_cpu_inference``.
    totals : Iterable[int]
        All distinct ``PackedBatch.target_total_tokens`` that will appear at
        runtime (typically the output of bucketing). Duplicates are deduped.
    batch_size : int, default 1
        Matches the ``bsz`` used by the packed runtime (always 1 for packed).
    """
    if not hasattr(model, "prepare_for_cpu_inference"):
        return
    unique_totals = sorted({int(t) for t in totals if int(t) > 0})
    if not unique_totals:
        return
    model.prepare_for_cpu_inference(seq_lens=unique_totals, batch_size=int(batch_size))


@dataclass
class PackedBatch:
    tokens: Tensor
    attn_mask: Tensor
    position_ids: Tensor
    seq_ranges: List[Tuple[int, int]]
    attn_ranges: List[Tuple[int, int]]
    batch_size: int
    target_total_tokens: int


class PackedRuntimeContext:
    def __init__(self, model):
        self.model = model
        self.layers = list(getattr(model, "layers", []))

    def set_pack_metadata(self, position_ids: Tensor, segment_ranges: Sequence[Tuple[int, int]]):
        for layer in self.layers:
            layer.self_attn._accesm_packed_position_ids = position_ids
            layer.self_attn._accesm_segment_ranges = tuple(segment_ranges)

    def clear_pack_metadata(self):
        for layer in self.layers:
            if hasattr(layer.self_attn, "_accesm_packed_position_ids"):
                delattr(layer.self_attn, "_accesm_packed_position_ids")
            if hasattr(layer.self_attn, "_accesm_segment_ranges"):
                delattr(layer.self_attn, "_accesm_segment_ranges")


def enable_segment_reset_rope(model):
    if getattr(model, "_accesm_segment_rope_enabled", False):
        return model

    from esm.multihead_attention import MultiheadAttention

    orig_forward = MultiheadAttention.forward

    def _forward_cpu_fastpath_packed(self, query, sdpa_mask, residual=None):
        tgt_len, bsz, embed_dim = query.size()
        packed_weight, packed_bias = self._get_packed_qkv()
        token_count = tgt_len * bsz
        qkv_context = self._qkv_contexts.get(token_count)
        if qkv_context is not None:
            qkv = qkv_context.linear(query)
        else:
            from esm import cpu_fastpath
            qkv = cpu_fastpath.linear_pointwise(
                query,
                packed_weight,
                packed_bias,
                training=self.training,
                enabled=self.enable_cpu_fastpath,
            )
        position_ids = getattr(self, "_accesm_packed_position_ids", None)
        if (
            _HAS_FUSED_QKV_SPLIT_ROPE
            and position_ids is not None
            and bsz == 1
            and self.head_dim == 64
            and qkv.dtype is torch.float32
            and qkv.device.type == "cpu"
            and not torch.compiler.is_compiling()
        ):
            # Single-dispatch: view + 3× permute/reshape + RoPE -> one C++ op.
            # Returns Q, K, V each [H, T, D] (bsz=1 fastpath).
            pos = position_ids.to(device=qkv.device, dtype=torch.long)
            inv_f = self.rot_emb.inv_freq.to(dtype=torch.float32)
            q, k, v = torch.ops.accesm.fused_qkv_split_rope(
                qkv, inv_f, pos, self.num_heads, self.head_dim
            )
            q = q.view(bsz, self.num_heads, tgt_len, self.head_dim)
            k = k.view(bsz, self.num_heads, tgt_len, self.head_dim)
            v = v.view(bsz, self.num_heads, tgt_len, self.head_dim)
        else:
            q, k, v = qkv.view(tgt_len, bsz, 3, self.num_heads, self.head_dim).unbind(dim=2)
            q = q.permute(1, 2, 0, 3).reshape(bsz * self.num_heads, tgt_len, self.head_dim)
            k = k.permute(1, 2, 0, 3).reshape(bsz * self.num_heads, tgt_len, self.head_dim)
            v = v.permute(1, 2, 0, 3).reshape(bsz * self.num_heads, tgt_len, self.head_dim)

            if position_ids is not None:
                q, k = _segment_rotary(q, k, self.rot_emb.inv_freq, position_ids)
            else:
                q, k = self.rot_emb(q, k)

            q = q.view(bsz, self.num_heads, tgt_len, self.head_dim)
            k = k.view(bsz, self.num_heads, tgt_len, self.head_dim)
            v = v.view(bsz, self.num_heads, tgt_len, self.head_dim)
        segment_ranges = getattr(self, "_accesm_segment_ranges", None)
        attn_is_tbe = False  # True if ``attn`` is already in [T, 1, E] layout.
        if segment_ranges is not None and bsz == 1:
            # THD fast path: write attention output directly as [T, H, D] so
            # the subsequent permute+reshape becomes a free view. Requires the
            # segments to form a contiguous partition of [0, T) and the usual
            # CPU / fp32 / head_dim==64 preconditions.
            if (
                _HAS_FUSED_SEGATTN_THD
                and q.device.type == "cpu"
                and q.dtype is torch.float32
                and self.head_dim == 64
                and not torch.compiler.is_compiling()
            ):
                offsets_list = [int(segment_ranges[0][0])]
                contiguous_part = True
                for start, end in segment_ranges:
                    if int(start) != offsets_list[-1]:
                        contiguous_part = False
                        break
                    offsets_list.append(int(end))
                if contiguous_part and offsets_list[-1] == tgt_len and offsets_list[0] == 0:
                    # q/k/v are currently [1, H, T, D]; the THD kernel expects
                    # [H, T, D] contiguous inputs.
                    q3 = q[0]  # view [H, T, D]
                    k3 = k[0]
                    v3 = v[0]
                    if not q3.is_contiguous():
                        q3 = q3.contiguous()
                    if not k3.is_contiguous():
                        k3 = k3.contiguous()
                    if not v3.is_contiguous():
                        v3 = v3.contiguous()
                    offsets = torch.as_tensor(offsets_list, dtype=torch.long)
                    attn = torch.ops.accesm.fused_segmented_attention_thd(
                        q3, k3, v3, offsets, self.num_heads, 1.0 / 8.0
                    )
                    # attn: [T, H, D]; reshape to [T, 1, E] is a free view.
                    attn = attn.view(tgt_len, bsz, embed_dim)
                    attn_is_tbe = True
            if not attn_is_tbe:
                attn = _segmented_sdpa(q, k, v, segment_ranges)
        else:
            attn = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=sdpa_mask,
                dropout_p=0.0,
            )
        if not attn_is_tbe:
            attn = attn.permute(2, 0, 1, 3).reshape(tgt_len, bsz, embed_dim)
        out_context = self._out_proj_contexts.get(token_count)
        from esm import cpu_fastpath
        if residual is not None:
            if out_context is not None:
                output = out_context.linear_add(attn, residual)
            else:
                output = cpu_fastpath.linear_add(
                    attn,
                    residual,
                    self.out_proj.weight,
                    self.out_proj.bias,
                    training=self.training,
                    enabled=self.enable_cpu_fastpath,
                )
        else:
            if out_context is not None:
                output = out_context.linear(attn)
            else:
                output = cpu_fastpath.linear_pointwise(
                    attn,
                    self.out_proj.weight,
                    self.out_proj.bias,
                    training=self.training,
                    enabled=self.enable_cpu_fastpath,
                )
        return output, None

    def forward_patched(
        self,
        query,
        key=None,
        value=None,
        key_padding_mask=None,
        incremental_state=None,
        need_weights=True,
        static_kv=False,
        attn_mask=None,
        before_softmax=False,
        need_head_weights=False,
    ):
        position_ids = getattr(self, "_accesm_packed_position_ids", None)
        if position_ids is None:
            return orig_forward(
                self,
                query,
                key,
                value,
                key_padding_mask,
                incremental_state,
                need_weights,
                static_kv,
                attn_mask,
                before_softmax,
                need_head_weights,
            )

        if need_head_weights:
            need_weights = True
        tgt_len, bsz, embed_dim = query.size()
        assert embed_dim == self.embed_dim

        if self._can_use_cpu_fastpath(
            query=query,
            key=key,
            value=value,
            incremental_state=incremental_state,
            need_weights=need_weights,
            static_kv=static_kv,
            before_softmax=before_softmax,
            need_head_weights=need_head_weights,
        ):
            fastpath_mask = self._build_sdpa_mask(
                bsz=bsz,
                tgt_len=tgt_len,
                src_len=tgt_len,
                dtype=query.dtype,
                device=query.device,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
            )
            if attn_mask is None or fastpath_mask is not None:
                return _forward_cpu_fastpath_packed(self, query=query, sdpa_mask=fastpath_mask)

        q = self.q_proj(query)
        k = self.k_proj(query)
        v = self.v_proj(query)
        q *= self.scaling
        q = q.contiguous().view(tgt_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.contiguous().view(-1, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.contiguous().view(-1, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        src_len = k.size(1)
        q, k = _segment_rotary(q, k, self.rot_emb.inv_freq, position_ids)

        segment_ranges = getattr(self, "_accesm_segment_ranges", None)
        if segment_ranges is not None and bsz == 1:
            q4 = q.view(bsz, self.num_heads, tgt_len, self.head_dim)
            k4 = k.view(bsz, self.num_heads, tgt_len, self.head_dim)
            v4 = v.view(bsz, self.num_heads, tgt_len, self.head_dim)
            attn = _segmented_sdpa(q4, k4, v4, segment_ranges)
            attn = attn.permute(2, 0, 1, 3).reshape(tgt_len, bsz, embed_dim)
            attn_weights_out = None
        else:
            attn_weights = torch.bmm(q, k.transpose(1, 2))
            if attn_mask is not None:
                attn_weights += attn_mask.unsqueeze(0)
            attn_weights_float = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32)
            attn_probs = attn_weights_float.type_as(attn_weights)
            attn = torch.bmm(attn_probs, v)
            attn = attn.transpose(0, 1).contiguous().view(tgt_len, bsz, embed_dim)
            attn_weights_out = None
            if need_weights:
                attn_weights_out = attn_weights_float.view(bsz, self.num_heads, tgt_len, src_len)
        attn = self.out_proj(attn)
        return attn, attn_weights_out

    MultiheadAttention.forward = forward_patched
    MultiheadAttention._forward_cpu_fastpath = _forward_cpu_fastpath_packed
    model._accesm_segment_rope_enabled = True
    model._accesm_segment_ctx = PackedRuntimeContext(model)
    return model




def _choose_bucket(total_tokens: int, bucket_sizes: Sequence[int] | None) -> int:
    if not bucket_sizes:
        return int(total_tokens)
    for bucket in sorted(int(x) for x in bucket_sizes):
        if total_tokens <= bucket:
            return bucket
    return int(total_tokens)

def _make_block_diagonal_mask(lengths: Sequence[int], device: torch.device, dtype: torch.dtype) -> Tensor:
    total = int(sum(lengths))
    mask = torch.full((total, total), torch.finfo(dtype).min, dtype=dtype, device=device)
    start = 0
    for length in lengths:
        end = start + int(length)
        mask[start:end, start:end] = 0
        start = end
    return mask


def pack_token_batch(tokens: Tensor, padding_idx: int, bucket_sizes: Sequence[int] | None = None) -> PackedBatch:
    assert tokens.dim() == 2
    lengths = tokens.ne(padding_idx).sum(-1).tolist()
    packed = []
    position_ids = []
    seq_ranges: List[Tuple[int, int]] = []
    attn_ranges: List[Tuple[int, int]] = []
    start = 0
    for i, length in enumerate(lengths):
        seq = tokens[i, :length]
        packed.append(seq)
        position_ids.append(torch.arange(length, dtype=torch.long, device=tokens.device))
        seq_ranges.append((start, start + int(length)))
        attn_ranges.append((start, start + int(length)))
        start += int(length)

    actual_total_tokens = start
    target_total_tokens = _choose_bucket(actual_total_tokens, bucket_sizes)
    if target_total_tokens > actual_total_tokens:
        pad_len = target_total_tokens - actual_total_tokens
        packed.append(tokens.new_full((pad_len,), padding_idx))
        position_ids.append(torch.arange(pad_len, dtype=torch.long, device=tokens.device))
        attn_ranges.append((actual_total_tokens, target_total_tokens))

    packed_tokens = torch.cat(packed, dim=0).unsqueeze(0)
    pos = torch.cat(position_ids, dim=0)
    attn_lengths = [end - start for start, end in attn_ranges]
    attn_mask = None
    return PackedBatch(
        tokens=packed_tokens,
        attn_mask=attn_mask,
        position_ids=pos,
        seq_ranges=seq_ranges,
        attn_ranges=attn_ranges,
        batch_size=tokens.size(0),
        target_total_tokens=target_total_tokens,
    )


def packed_mean_representations(model, packed: PackedBatch) -> Tensor:
    enable_segment_reset_rope(model)
    model._accesm_segment_ctx.set_pack_metadata(packed.position_ids, packed.attn_ranges)
    tokens = packed.tokens
    x = model.embed_scale * model.embed_tokens(tokens)
    if model.token_dropout:
        mask_tokens = tokens.eq(model.mask_idx)
        if mask_tokens.any():
            x = x.masked_fill(mask_tokens.unsqueeze(-1), 0.0)
            src_lengths = torch.full((tokens.size(0),), tokens.size(1), device=tokens.device)
            mask_ratio_train = 0.15 * 0.8
            mask_ratio_observed = mask_tokens.sum(-1).to(x.dtype) / src_lengths
            x = x * (1 - mask_ratio_train) / (1 - mask_ratio_observed)[:, None, None]
    x = x.transpose(0, 1)
    for layer in model.layers:
        x, _ = layer(x, self_attn_mask=None, self_attn_padding_mask=None, need_head_weights=False)
    x = model.emb_layer_norm_after(x)
    x = x.transpose(0, 1)[0]
    outs = []
    for start, end in packed.seq_ranges:
        if end - start <= 2:
            outs.append(x.new_zeros((model.embed_dim,)))
        else:
            outs.append(x[start + 1 : end - 1].mean(dim=0))
    model._accesm_segment_ctx.clear_pack_metadata()
    return torch.stack(outs, dim=0)
