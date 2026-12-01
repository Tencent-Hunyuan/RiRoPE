"""Dense chunked-prefill tests for OLMo3 dual-RoPE generation."""

import pytest
import torch
from transformers.cache_utils import DynamicCache, DynamicSlidingWindowLayer

import model  # noqa: F401 -- register olmo3_dual_rope
from model.olmo3_dual_rope import OlmoDualRopeConfig, OlmoDualRopeForCausalLM
import model.olmo3_dual_rope.modeling as dual_modeling


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _build(*, chunked: bool):
    cfg = OlmoDualRopeConfig(
        vocab_size=512,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=8,
        max_position_embeddings=4096,
        sliding_window=128,
        full_attn_interleave=2,
        layerwise_qk_norm=False,
        rope_parameters={
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 500000.0,
                "factor": 8.0,
                "original_max_position_embeddings": 512,
                "attention_factor": 1.2079441541679836,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 500000.0,
            },
        },
        chunk_prefill_size=190,
        chunk_prefill_threshold=64 if chunked else 0,
        use_cache=True,
        pad_token_id=None,
        eos_token_id=1,
        architectures=["OlmoDualRopeForCausalLM"],
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return OlmoDualRopeForCausalLM(cfg).to("cuda", torch.bfloat16).eval()


def _ids(length=540):
    torch.manual_seed(1234)
    return torch.randint(2, 512, (1, length), device="cuda")


@torch.no_grad()
def test_dense_chunked_prefill_matches_one_shot_and_cache_layout():
    full = _build(chunked=False)
    chunked = _build(chunked=True)
    chunked.load_state_dict(full.state_dict())
    ids = _ids()

    reference = full(input_ids=ids, use_cache=True).logits.float()
    got = chunked(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=True,
    )
    delta = got.logits.float() - reference
    assert delta.abs().max().item() < 0.5
    assert delta.square().mean().sqrt().item() < 0.05
    assert (got.logits.argmax(-1) == reference.argmax(-1)).float().mean().item() >= 0.99

    cache = got.past_key_values
    assert isinstance(cache, DynamicCache)
    assert cache.get_seq_length() == ids.shape[1]
    assert len(cache.layers) == chunked.config.num_hidden_layers
    for layer_idx, layer_type in enumerate(chunked.config.layer_types):
        layer_cache = cache.layers[layer_idx]
        assert layer_cache.get_seq_length() == ids.shape[1]
        if layer_type == "sliding_attention":
            assert isinstance(layer_cache, DynamicSlidingWindowLayer)
            assert layer_cache.keys.shape[-2] <= chunked.config.sliding_window - 1
        else:
            assert layer_cache.keys.shape[-2] == ids.shape[1]


@torch.no_grad()
def test_dense_chunked_prefill_then_cached_decode_and_generate():
    full = _build(chunked=False)
    chunked = _build(chunked=True)
    chunked.load_state_dict(full.state_dict())
    ids = _ids(533)

    ref_prefill = full(input_ids=ids[:, :532], use_cache=True, logits_to_keep=1)
    got_prefill = chunked(
        input_ids=ids[:, :532],
        attention_mask=torch.ones_like(ids[:, :532]),
        use_cache=True,
        logits_to_keep=1,
    )
    assert torch.equal(got_prefill.logits.argmax(-1), ref_prefill.logits.argmax(-1))

    ref_decode = full(
        input_ids=ids[:, 532:],
        past_key_values=ref_prefill.past_key_values,
        use_cache=True,
        logits_to_keep=1,
    )
    got_decode = chunked(
        input_ids=ids[:, 532:],
        past_key_values=got_prefill.past_key_values,
        use_cache=True,
        logits_to_keep=1,
    )
    assert torch.equal(got_decode.logits.argmax(-1), ref_decode.logits.argmax(-1))
    assert got_decode.past_key_values.get_seq_length() == 533

    prompt = ids[:, :300]
    reference_tokens = full.generate(
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        max_new_tokens=3,
        do_sample=False,
        use_cache=True,
    )
    got_tokens = chunked.generate(
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        max_new_tokens=3,
        do_sample=False,
        use_cache=True,
    )
    assert torch.equal(got_tokens, reference_tokens)


@torch.no_grad()
def test_chunk_gate_accepts_all_ones_mask_and_rejects_padded_mask(monkeypatch):
    chunked = _build(chunked=True)
    ids = _ids(260)
    calls = []
    original = dual_modeling._dense_chunked_prefill

    def counted(*args, **kwargs):
        calls.append(kwargs["inputs_embeds"].shape[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(dual_modeling, "_dense_chunked_prefill", counted)
    chunked(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=True,
        logits_to_keep=1,
    )
    assert calls == [260]

    calls.clear()
    padded_mask = torch.ones_like(ids)
    padded_mask[:, :4] = 0
    chunked(
        input_ids=ids,
        attention_mask=padded_mask,
        use_cache=True,
        logits_to_keep=1,
    )
    assert calls == []


def test_chunk_prefill_config_validation():
    with pytest.raises(ValueError, match="chunk_prefill_size must be positive"):
        OlmoDualRopeConfig(chunk_prefill_size=0, chunk_prefill_threshold=1)
    with pytest.raises(ValueError, match="chunk_prefill_threshold must be >= 0"):
        OlmoDualRopeConfig(chunk_prefill_threshold=-1)
