"""Standalone HF loss and RoPE precision, without VeOmni loss patches."""
from functools import partial

import pytest
import torch
import torch.nn.functional as F

from model.olmo3_dual_rope import OlmoDualRopeConfig, OlmoDualRopeForCausalLM
from model.olmo3_dual_rope.modeling import OlmoDualRopeRotaryEmbedding


def config():
    return OlmoDualRopeConfig(
        vocab_size=32, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, sliding_window=8,
        full_attn_interleave=2, pad_token_id=0, eos_token_id=1,
        layer_types=["sliding_attention", "full_attention"],
        max_position_embeddings=32,
        rope_parameters={
            "full_attention": {"rope_type": "yarn", "rope_theta": 500000.0,
                               "factor": 4.0, "original_max_position_embeddings": 8},
            "sliding_attention": {"rope_type": "default", "rope_theta": 500000.0},
        },
    )


def test_stock_hf_loss_and_gradient_match_shifted_cross_entropy():
    cfg = config()
    cfg._attn_implementation = "eager"
    net = OlmoDualRopeForCausalLM(cfg).eval()
    ids = torch.tensor([[2, 3, 4, 5, 6]])
    labels = ids.clone()
    labels[:, 2] = -100
    out = net(input_ids=ids, labels=labels, use_cache=False, logits_to_keep=1)
    expected = F.cross_entropy(out.logits[:, :-1].reshape(-1, 32), labels[:, 1:].reshape(-1))
    torch.testing.assert_close(out.loss, expected)
    out.loss.backward()
    assert torch.isfinite(net.lm_head.weight.grad).all()
    assert net.lm_head.weight.grad.abs().sum() > 0


def test_fused_loss_receives_hidden_states_without_materializing_logits():
    cfg = config()
    cfg._attn_implementation = "eager"
    net = OlmoDualRopeForCausalLM(cfg).eval()
    def fused(*, logits, hidden_states, weights, **kwargs):
        assert logits is None
        assert hidden_states.shape == (1, 5, 64)
        return hidden_states.square().mean() + weights.square().mean(), None, {}
    net.loss_function = partial(fused)
    def reject_projection(*args):
        raise AssertionError("fused loss should own the projection")
    net.lm_head.register_forward_pre_hook(reject_projection)
    ids = torch.tensor([[2, 3, 4, 5, 6]])
    out = net(input_ids=ids, labels=ids, use_cache=False)
    out.loss.backward()
    assert out.logits is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rotary_frequencies_survive_dtype_conversion(dtype):
    rotary = OlmoDualRopeRotaryEmbedding(config())
    reference = {k: v.clone() for k, v in rotary.named_buffers()}
    rotary.to(dtype=dtype).to(dtype=torch.float32)
    for name, value in rotary.named_buffers():
        assert value.dtype == torch.float32
        torch.testing.assert_close(value, reference[name], rtol=0, atol=0)


def test_hf_bf16_reload_keeps_rope_frequency_precision(tmp_path):
    cfg = config()
    cfg._attn_implementation = "eager"
    original = OlmoDualRopeForCausalLM(cfg)
    original.save_pretrained(tmp_path)
    restored = OlmoDualRopeForCausalLM.from_pretrained(
        tmp_path, dtype=torch.bfloat16, attn_implementation="eager"
    )
    reference = dict(original.model.rotary_emb.named_buffers())
    for name, value in restored.model.rotary_emb.named_buffers():
        assert value.dtype == torch.float32
        torch.testing.assert_close(value, reference[name], rtol=0, atol=0)
