"""Cached decode and chunked-prefill tests for OLMo3 MSA LogGate."""

import pytest
import torch
from transformers.cache_utils import DynamicCache, DynamicSlidingWindowLayer

import model  # noqa: F401 -- register olmo3_msa_loggate
from model.olmo3_msa_loggate import (
    MSALogGateForCausalLM,
    Olmo3MSALogGateConfig,
)
from model.olmo3_msa_loggate.msa_attention import MSALogGateAttention


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

SEQ_LEN = 540
PREFILL_LEN = 532


@pytest.mark.parametrize("rope_mode", ["vanilla_rope", "yarn", "hope", "rirope", "nope"])
@pytest.mark.parametrize("keep", [1, 205, 0])
@torch.no_grad()
def test_chunked_prefill_retains_only_requested_hidden_rows(rope_mode, keep):
    net = _build(chunked=True, rope_mode=rope_mode)
    ids = _ids()
    reference = net(input_ids=ids, use_cache=True)
    normalized_rows = []
    handle = net.model.norm.register_forward_pre_hook(
        lambda module, inputs: normalized_rows.append(inputs[0].shape[1])
    )
    got = net(input_ids=ids, use_cache=True, logits_to_keep=keep)
    handle.remove()
    assert sum(normalized_rows) == (keep or ids.shape[1])
    torch.testing.assert_close(got.logits, reference.logits[:, -keep:, :], rtol=0, atol=0)
    for actual, expected in zip(got.past_key_values.layers, reference.past_key_values.layers):
        if actual.is_initialized:
            torch.testing.assert_close(actual.keys, expected.keys, rtol=0, atol=0)
            torch.testing.assert_close(actual.values, expected.values, rtol=0, atol=0)
    # Decode uses the complete cache even when the LM head saw only one row.
    token = torch.tensor([[2]], device="cuda")
    next_got = net(input_ids=token, past_key_values=got.past_key_values, use_cache=True)
    next_ref = net(input_ids=token, past_key_values=reference.past_key_values, use_cache=True)
    torch.testing.assert_close(next_got.logits, next_ref.logits, rtol=0, atol=0)


@torch.no_grad()
def test_chunk_hidden_retention_preserves_tensor_indices_and_labels():
    net = _build(chunked=True, rope_mode="rirope")
    ids = _ids()
    reference = net(input_ids=ids, use_cache=False)
    indices = torch.tensor([0, 200, 539], device="cuda")
    selected = net(input_ids=ids, use_cache=False, logits_to_keep=indices)
    torch.testing.assert_close(selected.logits, reference.logits[:, indices], rtol=0, atol=0)
    loss_output = net(input_ids=ids, labels=ids, use_cache=False, logits_to_keep=1)
    assert loss_output.logits.shape == reference.logits.shape
    assert torch.isfinite(loss_output.loss)
    hidden = net(input_ids=ids, use_cache=True, output_hidden_states=True, logits_to_keep=1)
    assert hidden.hidden_states[-1].shape[1] == ids.shape[1]


def _build(*, chunked=False, rope_mode="vanilla_rope"):
    rope_parameters = None
    if rope_mode in ("yarn", "hope"):
        rope_parameters = {
            "full_attention": {
                "rope_type": "yarn" if rope_mode == "yarn" else "default",
                "rope_theta": 500000.0,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 500000.0,
            },
        }
        if rope_mode == "yarn":
            rope_parameters["full_attention"].update(
                {
                    "factor": 8.0,
                    "original_max_position_embeddings": 512,
                    "attention_factor": 1.2079441541679836,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                }
            )
    cfg = Olmo3MSALogGateConfig(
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
        msa_block_size=128,
        msa_topk=2,
        msa_force_local_blocks=0,
        msa_score_transform="logsoftmax-ps",
        msa_softmax1=True,
        msa_rope_mode=rope_mode,
        msa_index_rope=rope_mode not in ("rirope", "nope"),
        msa_hope_context_length=4096 if rope_mode == "hope" else None,
        msa_hope_period_multiplier=2.0,
        rope_parameters=rope_parameters,
        index_head_dim=64,
        index_n_heads=1,
        # Deliberately not block-aligned: token-level caches must let a later
        # chunk complete the previous partial 128-token block correctly.
        chunk_prefill_size=190,
        chunk_prefill_threshold=64 if chunked else 0,
        use_cache=True,
        pad_token_id=None,
        eos_token_id=1,
        architectures=["Olmo3MSALogGateForCausalLM"],
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return MSALogGateForCausalLM(cfg).to("cuda", torch.bfloat16).eval()


def _ids(length=SEQ_LEN):
    torch.manual_seed(1234)
    return torch.randint(2, 512, (1, length), device="cuda")


@pytest.mark.parametrize("rope_mode", ["vanilla_rope", "hope", "nope"])
@torch.no_grad()
def test_one_shot_cached_prefill_matches_no_cache(rope_mode):
    m = _build(rope_mode=rope_mode)
    ids = _ids()
    reference = m(input_ids=ids, use_cache=False).logits
    cached = m(input_ids=ids, use_cache=True)

    torch.testing.assert_close(cached.logits, reference, rtol=0, atol=0)
    assert isinstance(cached.past_key_values, DynamicCache)
    assert cached.past_key_values.get_seq_length() == ids.shape[1]


@torch.no_grad()
def test_decode_uses_full_main_and_indexer_prefix():
    m = _build()
    ids = _ids(PREFILL_LEN + 1)
    out = m(input_ids=ids[:, :PREFILL_LEN], use_cache=True, logits_to_keep=1)
    cache = out.past_key_values

    seen = []
    handles = []
    for layer in m.model.layers:
        if not isinstance(layer.self_attn, MSALogGateAttention):
            continue
        original = layer.self_attn.msa_func

        def capture(*args, _original=original, **kwargs):
            seen.append((args[1].shape[0], args[4].shape[0]))
            return _original(*args, **kwargs)

        layer.self_attn.msa_func = capture
        handles.append((layer.self_attn, original))

    try:
        m(
            input_ids=ids[:, -1:],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
    finally:
        for attention, original in handles:
            attention.msa_func = original

    assert seen
    assert all(main_k == PREFILL_LEN + 1 for main_k, _ in seen)
    assert all(index_k == PREFILL_LEN + 1 for _, index_k in seen)


@pytest.mark.parametrize("rope_mode", ["vanilla_rope", "hope", "nope"])
@torch.no_grad()
def test_teacher_forced_matches_incremental_decode(rope_mode):
    m = _build(rope_mode=rope_mode)
    ids = _ids()
    reference = m(input_ids=ids, use_cache=False).logits.float()
    out = m(input_ids=ids[:, :PREFILL_LEN], use_cache=True)
    cache = out.past_key_values
    decoded = [out.logits[:, -1:].float()]
    for position in range(PREFILL_LEN, SEQ_LEN):
        out = m(
            input_ids=ids[:, position : position + 1],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
        decoded.append(out.logits.float())

    decoded = torch.cat(decoded, dim=1)
    reference = reference[:, PREFILL_LEN - 1 :]
    delta = decoded - reference
    if rope_mode == "nope":
        # The NoPE path can quantize two near-tied bf16 logits to exactly the
        # same value between rectangular cached attention and one-shot attention.
        # Guard the numerical result more tightly than the legacy generic bound,
        # while allowing argmax tie-breaking to differ at an isolated position.
        assert delta.abs().max().item() < 0.05
        assert delta.square().mean().sqrt().item() < 0.01
        assert (
            decoded.argmax(-1) == reference.argmax(-1)
        ).float().mean().item() >= 0.85
    else:
        assert delta.abs().max().item() < 0.5
        assert delta.square().mean().sqrt().item() < 0.05
        assert torch.equal(decoded.argmax(-1), reference.argmax(-1))
    assert cache.get_seq_length() == SEQ_LEN


@pytest.mark.parametrize("rope_mode", ["vanilla_rope", "hope", "nope"])
@torch.no_grad()
def test_decode_crosses_msa_block_boundary(rope_mode):
    m = _build(rope_mode=rope_mode)
    ids = _ids(132)
    reference = m(input_ids=ids, use_cache=False).logits.float()
    out = m(input_ids=ids[:, :126], use_cache=True)
    cache = out.past_key_values
    decoded = [out.logits[:, -1:].float()]
    for position in range(126, ids.shape[1]):
        out = m(
            input_ids=ids[:, position : position + 1],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
        decoded.append(out.logits.float())

    decoded = torch.cat(decoded, dim=1)
    reference = reference[:, 125:]
    assert torch.equal(decoded.argmax(-1), reference.argmax(-1))
    assert cache.get_seq_length() == ids.shape[1]


@pytest.mark.parametrize("rope_mode", ["vanilla_rope", "yarn", "hope", "nope"])
@torch.no_grad()
def test_chunked_prefill_matches_one_shot_and_returns_complete_cache(rope_mode):
    full = _build(chunked=False, rope_mode=rope_mode)
    chunked = _build(chunked=True, rope_mode=rope_mode)
    chunked.load_state_dict(full.state_dict())
    ids = _ids()

    reference = full(input_ids=ids, use_cache=True).logits.float()
    got = chunked(input_ids=ids, use_cache=True)
    delta = got.logits.float() - reference
    assert delta.abs().max().item() < 1.0
    assert delta.square().mean().sqrt().item() < 0.05
    assert (got.logits.argmax(-1) == reference.argmax(-1)).float().mean().item() >= 0.95

    cache = got.past_key_values
    assert cache.get_seq_length() == ids.shape[1]
    assert len(cache.layers) == 2 * chunked.config.num_hidden_layers
    for layer_idx, decoder_layer in enumerate(chunked.model.layers):
        main_cache = cache.layers[layer_idx]
        if isinstance(decoder_layer.self_attn, MSALogGateAttention):
            assert main_cache.get_seq_length() == ids.shape[1]
            assert cache.layers[
                chunked.config.num_hidden_layers + layer_idx
            ].get_seq_length() == ids.shape[1]
        else:
            assert isinstance(main_cache, DynamicSlidingWindowLayer)
            assert main_cache.get_seq_length() == ids.shape[1]
            assert main_cache.keys.shape[-2] <= chunked.config.sliding_window - 1


@pytest.mark.parametrize("rope_mode", ["vanilla_rope", "yarn", "hope", "nope"])
@torch.no_grad()
def test_internal_chunked_prefill_can_hide_its_temporary_cache(rope_mode):
    full = _build(chunked=False, rope_mode=rope_mode)
    chunked = _build(chunked=True, rope_mode=rope_mode)
    chunked.load_state_dict(full.state_dict())
    ids = _ids()

    reference = full(input_ids=ids, use_cache=False).logits.float()
    got = chunked(input_ids=ids, use_cache=False)
    delta = got.logits.float() - reference
    assert delta.abs().max().item() < 1.0
    assert delta.square().mean().sqrt().item() < 0.05
    assert (got.logits.argmax(-1) == reference.argmax(-1)).float().mean().item() >= 0.95
    assert got.past_key_values is None


@torch.no_grad()
def test_external_chunked_prefill_matches_one_shot():
    m = _build(chunked=False)
    ids = _ids()
    reference = m(input_ids=ids, use_cache=True).logits.float()
    cache = None
    chunks = []
    for start in range(0, ids.shape[1], 190):
        end = min(start + 190, ids.shape[1])
        out = m(
            input_ids=ids[:, start:end],
            past_key_values=cache,
            cache_position=torch.arange(start, end, device="cuda"),
            use_cache=True,
            logits_to_keep=end - start,
        )
        cache = out.past_key_values
        chunks.append(out.logits.float())

    got = torch.cat(chunks, dim=1)
    delta = got - reference
    assert delta.abs().max().item() < 1.0
    assert delta.square().mean().sqrt().item() < 0.05
    assert (got.argmax(-1) == reference.argmax(-1)).float().mean().item() >= 0.95
    assert cache.get_seq_length() == ids.shape[1]


@torch.no_grad()
def test_chunked_prefill_then_decode_and_generate():
    m = _build(chunked=True)
    ids = _ids()
    reference = m(input_ids=ids, use_cache=False).logits.float()
    out = m(input_ids=ids[:, :PREFILL_LEN], use_cache=True)
    cache = out.past_key_values
    decoded = [out.logits[:, -1:].float()]
    for position in range(PREFILL_LEN, SEQ_LEN):
        out = m(
            input_ids=ids[:, position : position + 1],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
        decoded.append(out.logits.float())

    decoded = torch.cat(decoded, dim=1)
    reference = reference[:, PREFILL_LEN - 1 :]
    assert (decoded.argmax(-1) == reference.argmax(-1)).float().mean().item() >= 0.95
    assert cache.get_seq_length() == SEQ_LEN

    prompt = ids[:, :300]
    generated = m.generate(
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        max_new_tokens=3,
        do_sample=False,
        use_cache=True,
    )
    assert generated.shape == (1, 303)
    assert torch.equal(generated[:, :300], prompt)


@torch.no_grad()
def test_cached_inference_rejects_unsupported_inputs():
    m = _build()
    ids = _ids(256)
    with pytest.raises(ValueError, match="batch_size=1"):
        m(input_ids=ids.expand(2, -1), use_cache=True)

    mask = torch.ones_like(ids)
    mask[:, :4] = 0
    with pytest.raises(ValueError, match="must not contain zeroes"):
        m(input_ids=ids, attention_mask=mask, use_cache=True)

    with pytest.raises(ValueError, match="position_ids to equal"):
        m(
            input_ids=ids,
            position_ids=torch.arange(256, device="cuda").add(1).unsqueeze(0),
            use_cache=True,
        )

    with pytest.raises(ValueError, match="transformers Cache"):
        m(input_ids=ids, past_key_values=object(), use_cache=True)


@pytest.mark.parametrize(
    "rope_mode", ["vanilla_rope", "yarn", "hope", "rirope", "nope"]
)
@torch.no_grad()
def test_cache_path_is_finite_for_all_rope_modes(rope_mode):
    m = _build(rope_mode=rope_mode)
    ids = _ids(300)
    out = m(input_ids=ids[:, :299], use_cache=True, logits_to_keep=1)
    out = m(
        input_ids=ids[:, -1:],
        past_key_values=out.past_key_values,
        use_cache=True,
        logits_to_keep=1,
    )
    assert torch.isfinite(out.logits).all()
    assert out.past_key_values.get_seq_length() == 300
