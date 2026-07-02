import torch
import torch.nn as nn

from esm import (
    CPUInferenceConfig,
    optimize_for_cpu_inference,
    recommended_cpu_config,
    recommended_keep_last_layers_fp32,
    recommended_cpu_precision,
    recommended_cpu_threads,
)
from esm.model.esm2 import ESM2
from esm.modules import TransformerLayer


def _set_cpu_fastpath(module, enabled):
    for submodule in module.modules():
        if hasattr(submodule, "enable_cpu_fastpath"):
            submodule.enable_cpu_fastpath = enabled


def _run_layer(layer, x, padding_mask=None):
    with torch.no_grad():
        return layer(
            x.clone(),
            self_attn_padding_mask=padding_mask,
            need_head_weights=False,
        )


def test_transformer_layer_cpu_fastpath_matches_reference():
    torch.manual_seed(0)

    layer = TransformerLayer(
        embed_dim=128,
        ffn_embed_dim=512,
        attention_heads=4,
        add_bias_kv=False,
        use_esm1b_layer_norm=True,
        use_rotary_embeddings=True,
    ).eval()

    x = torch.randn(19, 2, 128)
    padding_mask = torch.zeros(2, 19, dtype=torch.bool)
    padding_mask[0, -3:] = True

    _set_cpu_fastpath(layer, False)
    ref_out, ref_attn = _run_layer(layer, x, padding_mask)

    _set_cpu_fastpath(layer, True)
    fast_out, fast_attn = _run_layer(layer, x, padding_mask)

    assert ref_attn is None
    assert fast_attn is None
    assert torch.allclose(fast_out, ref_out, atol=1e-5, rtol=1e-5)


def test_transformer_layer_cpu_fastpath_supports_attention_mask():
    torch.manual_seed(1)

    layer = TransformerLayer(
        embed_dim=128,
        ffn_embed_dim=512,
        attention_heads=4,
        add_bias_kv=False,
        use_esm1b_layer_norm=True,
        use_rotary_embeddings=True,
    ).eval()

    x = torch.randn(11, 1, 128)
    attn_mask = torch.zeros(11, 11)
    attn_mask[:, -1] = torch.finfo(attn_mask.dtype).min

    _set_cpu_fastpath(layer, False)
    ref_out, _ = _run_layer(layer, x)
    with torch.no_grad():
        ref_masked_out, _ = layer(
            x.clone(),
            self_attn_mask=attn_mask,
            need_head_weights=False,
        )

    _set_cpu_fastpath(layer, True)
    fast_out, _ = _run_layer(layer, x)
    with torch.no_grad():
        fast_masked_out, _ = layer(
            x.clone(),
            self_attn_mask=attn_mask,
            need_head_weights=False,
        )

    assert torch.allclose(fast_out, ref_out, atol=1e-5, rtol=1e-5)
    assert torch.allclose(fast_masked_out, ref_masked_out, atol=1e-5, rtol=1e-5)


def test_esm2_cpu_fastpath_matches_reference():
    torch.manual_seed(2)

    model = ESM2(
        num_layers=2,
        embed_dim=128,
        attention_heads=4,
        token_dropout=False,
    ).eval()

    tokens = torch.randint(4, 30, (2, 23), dtype=torch.long)
    tokens[0, -4:] = model.padding_idx

    _set_cpu_fastpath(model, False)
    with torch.no_grad():
        ref = model(tokens, repr_layers=[2], need_head_weights=False)

    _set_cpu_fastpath(model, True)
    with torch.no_grad():
        fast = model(tokens, repr_layers=[2], need_head_weights=False)

    assert torch.allclose(fast["logits"], ref["logits"], atol=1e-4, rtol=1e-4)
    assert torch.allclose(
        fast["representations"][2],
        ref["representations"][2],
        atol=1e-4,
        rtol=1e-4,
    )


def test_esm2_prepare_for_cpu_inference_preserves_outputs():
    torch.manual_seed(3)

    model = ESM2(
        num_layers=2,
        embed_dim=128,
        attention_heads=4,
        token_dropout=False,
    ).eval()
    _set_cpu_fastpath(model, True)
    model.prepare_for_cpu_inference(seq_lens=(16, 32), batch_size=1)

    tokens = torch.randint(4, 30, (1, 16), dtype=torch.long)
    with torch.no_grad():
        prepared = model(tokens, repr_layers=[2], need_head_weights=False)

    _set_cpu_fastpath(model, False)
    with torch.no_grad():
        reference = model(tokens, repr_layers=[2], need_head_weights=False)

    assert torch.allclose(prepared["logits"], reference["logits"], atol=1e-4, rtol=1e-4)
    assert torch.allclose(
        prepared["representations"][2],
        reference["representations"][2],
        atol=1e-4,
        rtol=1e-4,
    )


def test_optimize_for_cpu_inference_enables_fastpath():
    model = ESM2(
        num_layers=2,
        embed_dim=128,
        attention_heads=4,
        token_dropout=False,
    )
    optimize_for_cpu_inference(
        model,
        CPUInferenceConfig(
            fastpath=True,
            threads=None,
            interop_threads=None,
            prewarm_seq_lens=(16,),
            batch_size=1,
        ),
    )

    enabled = [
        getattr(module, "enable_cpu_fastpath")
        for module in model.modules()
        if hasattr(module, "enable_cpu_fastpath")
    ]
    assert enabled
    assert all(enabled)


def test_recommended_cpu_threads():
    assert recommended_cpu_threads(256) == 20
    assert recommended_cpu_threads(512) == 20
    assert recommended_cpu_threads(1024) == 24


def test_recommended_cpu_precision():
    assert recommended_cpu_precision(128) == "fp32"
    assert recommended_cpu_precision(256) == "fp32"
    assert recommended_cpu_precision(512) == "fp32"


def test_recommended_keep_last_layers_fp32():
    assert recommended_keep_last_layers_fp32(128, "dynamic_int8_ffn") == 0
    assert recommended_keep_last_layers_fp32(256, "dynamic_int8_ffn") == 0
    assert recommended_keep_last_layers_fp32(512, "dynamic_int8_ffn") == 4
    assert recommended_keep_last_layers_fp32(512, "fp32") == 4


def test_recommended_cpu_config():
    cfg = recommended_cpu_config(128)
    assert cfg.precision == "fp32"
    assert cfg.threads == 20
    assert cfg.keep_last_layers_fp32 == 4

    cfg = recommended_cpu_config(1024)
    assert cfg.precision == "fp32"
    assert cfg.threads == 24


def test_dynamic_int8_ffn_profile_is_selective():
    model = ESM2(
        num_layers=4,
        embed_dim=128,
        attention_heads=4,
        token_dropout=False,
    )
    optimize_for_cpu_inference(
        model,
        CPUInferenceConfig(
            fastpath=True,
            threads=None,
            interop_threads=None,
            prewarm_seq_lens=(),
            precision="dynamic_int8_ffn",
            keep_last_layers_fp32=1,
        ),
    )

    first_layer = model.layers[0]
    last_layer = model.layers[-1]

    assert not isinstance(first_layer.fc1, nn.Linear)
    assert not isinstance(first_layer.fc2, nn.Linear)
    assert isinstance(last_layer.fc1, nn.Linear)
    assert isinstance(last_layer.fc2, nn.Linear)
    assert first_layer.enable_cpu_fastpath_attention
    assert not first_layer.enable_cpu_fastpath_ffn


def test_auto_precision_profile_uses_seq_len_hint():
    model = ESM2(
        num_layers=6,
        embed_dim=128,
        attention_heads=4,
        token_dropout=False,
    )
    optimize_for_cpu_inference(
        model,
        CPUInferenceConfig(
            fastpath=True,
            threads=None,
            interop_threads=None,
            prewarm_seq_lens=(),
            precision="auto",
            seq_len_hint=128,
            keep_last_layers_fp32=1,
        ),
    )
    assert isinstance(model.layers[0].fc1, nn.Linear)
