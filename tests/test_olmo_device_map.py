import pytest

from evaluation.device_map import build_device_map


def config():
    return {"model_type": "olmo3_msa_loggate", "num_hidden_layers": 32,
            "layer_types": ["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(32)]}


@pytest.mark.parametrize("cards", [1, 2, 4, 8])
def test_maps_balance_long_kv_and_keep_whole_layers(cards):
    cfg = config()
    mapping = build_device_map(cfg, cards)
    for device in range(cards):
        layers = [i for i in range(32) if mapping[f"model.layers.{i}"] == device]
        assert layers == list(range(device * 32 // cards, (device + 1) * 32 // cards))
        assert sum(cfg["layer_types"][i] == "full_attention" for i in layers) == 8 // cards
    assert mapping["model.embed_tokens"] == 0
    assert mapping["lm_head"] == cards - 1


def test_map_rejects_unbalanced_kv():
    cfg = config()
    cfg["layer_types"][3] = "sliding_attention"
    with pytest.raises(ValueError, match="unbalance"):
        build_device_map(cfg, 2)


@pytest.mark.skipif(__import__("torch").cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("mode", ["rirope", "nope"])
def test_real_kernels_device_map_generate_is_bit_exact(mode):
    import gc
    import torch
    from accelerate import dispatch_model
    import model  # noqa: F401
    from model.olmo3_msa_loggate import MSALogGateForCausalLM, Olmo3MSALogGateConfig

    torch.cuda.set_device(0)
    cfg = Olmo3MSALogGateConfig(
        vocab_size=512, hidden_size=512, intermediate_size=1024,
        num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=8,
        max_position_embeddings=4096, sliding_window=128, full_attn_interleave=2,
        layerwise_qk_norm=False, msa_block_size=128, msa_topk=2,
        msa_rope_mode=mode, msa_index_rope=False, index_head_dim=64, index_n_heads=1,
        chunk_prefill_size=190, chunk_prefill_threshold=64,
        use_cache=True, pad_token_id=0, eos_token_id=None,
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(1234)
    m = MSALogGateForCausalLM(cfg).to("cuda:0", torch.bfloat16).eval()
    ids = torch.randint(2, 512, (1, 1025), device="cuda:0")
    options = dict(max_new_tokens=50, min_new_tokens=50, do_sample=False, use_cache=True,
                   return_dict_in_generate=True, output_scores=True, eos_token_id=None, pad_token_id=0)
    with torch.inference_mode():
        out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **options)
    tokens = out.sequences.cpu()
    scores = torch.stack([s.cpu() for s in out.scores])
    del out
    gc.collect()
    mapping = build_device_map(cfg.to_dict(), 2)
    m = dispatch_model(m, device_map=mapping, skip_keys=m._skip_keys_device_placement)
    with torch.inference_mode():
        got = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **options)
    assert torch.equal(tokens, got.sequences.cpu())
    assert torch.equal(scores, torch.stack([s.cpu() for s in got.scores]))
    assert got.past_key_values.get_seq_length() == 1025 + 49
    for idx, layer in enumerate(got.past_key_values.layers):
        tensor = getattr(layer, "keys", None)
        if tensor is not None:
            assert tensor.device.index == (idx % 4) // 2
    del got, m
    gc.collect()
    for device in range(2):
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
