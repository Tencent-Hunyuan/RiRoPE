"""End-to-end tests for OLMo3 MSA LogGate (production focus MSA kernels)."""

import importlib
import inspect
from types import SimpleNamespace

import pytest
import torch
from transformers.models.olmo3.configuration_olmo3 import Olmo3Config
from transformers.models.olmo3.modeling_olmo3 import Olmo3ForCausalLM, Olmo3Model

import model  # noqa: F401 -- registry side effects
from model.olmo3_msa_loggate import (
    MSALogGateForCausalLM,
    MSALogGateModel,
    Olmo3MSALogGateConfig,
)
from model.olmo3_msa_loggate.msa_attention import (
    MSALogGateAttention,
    _grouped_minimax_sparse_attention,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _cfg(msa_rope_mode="vanilla_rope"):
    rope_parameters = None
    if msa_rope_mode in ("yarn", "hope"):
        rope_parameters = {
            "full_attention": {
                "rope_type": "yarn" if msa_rope_mode == "yarn" else "default",
                "rope_theta": 500000.0,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 500000.0,
            },
        }
        if msa_rope_mode == "yarn":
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
        sliding_window=512,
        full_attn_interleave=2,
        layerwise_qk_norm=False,
        msa_block_size=128,
        msa_topk=16,
        msa_force_local_blocks=0,
        msa_score_transform="logsoftmax-ps",
        msa_softmax1=True,
        msa_rope_mode=msa_rope_mode,
        msa_index_rope=msa_rope_mode not in ("rirope", "nope"),
        msa_hope_context_length=4096 if msa_rope_mode == "hope" else None,
        msa_hope_period_multiplier=2.0,
        rope_parameters=rope_parameters,
        index_head_dim=64,
        index_n_heads=1,
        use_cache=False,
        pad_token_id=None,
        eos_token_id=1,
        architectures=["Olmo3MSALogGateForCausalLM"],
    )
    cfg._attn_implementation = "flash_attention_2"
    return cfg


def test_layer_placement_and_experiment_defaults():
    cfg = _cfg()
    m = MSALogGateForCausalLM(cfg)
    assert [isinstance(x.self_attn, MSALogGateAttention) for x in m.model.layers] == [
        False,
        True,
        False,
        True,
    ]
    assert cfg.msa_block_size == 128
    assert cfg.msa_topk == 16
    assert cfg.msa_force_local_blocks == 0
    assert cfg.msa_score_transform == "logsoftmax-ps"
    assert cfg.msa_softmax1 is True
    assert cfg.msa_rope_mode == "vanilla_rope"
    assert cfg.msa_index_rope is True
    assert cfg.index_n_heads == 1 and cfg.num_key_value_heads == 8
    assert cfg.chunk_prefill_size == 4096
    assert cfg.chunk_prefill_threshold == 0


def test_modeling_package_is_self_contained():
    modeling = importlib.import_module("model.olmo3_msa_loggate.modeling")
    attention = importlib.import_module("model.olmo3_msa_loggate.msa_attention")
    assert "olmo3_hils_retriever" not in inspect.getsource(modeling)
    assert "olmo3_hils_retriever" not in inspect.getsource(attention)
    assert modeling.Olmo3DecoderLayer.__module__ == (
        "transformers.models.olmo3.modeling_olmo3"
    )
    assert modeling.Olmo3RMSNorm.__module__ == (
        "transformers.models.olmo3.modeling_olmo3"
    )
    assert issubclass(Olmo3MSALogGateConfig, Olmo3Config)
    assert issubclass(MSALogGateModel, Olmo3Model)
    assert issubclass(MSALogGateForCausalLM, Olmo3ForCausalLM)
    assert issubclass(MSALogGateAttention, modeling.Olmo3Attention)


def test_hf_embedding_and_decoder_accessors():
    model = MSALogGateForCausalLM(_cfg())
    assert model.get_input_embeddings() is model.model.embed_tokens
    assert model.get_output_embeddings() is model.lm_head
    assert model.get_decoder() is model.model

    input_embeddings = torch.nn.Embedding(
        model.config.vocab_size, model.config.hidden_size
    )
    output_embeddings = torch.nn.Linear(
        model.config.hidden_size, model.config.vocab_size, bias=False
    )
    decoder = MSALogGateModel(_cfg())
    model.set_decoder(decoder)
    model.set_input_embeddings(input_embeddings)
    model.set_output_embeddings(output_embeddings)

    assert model.get_input_embeddings() is input_embeddings
    assert model.get_output_embeddings() is output_embeddings
    assert model.get_decoder() is decoder


def test_rirope_requires_nope_indexer():
    with pytest.raises(ValueError, match="requires msa_index_rope=False"):
        Olmo3MSALogGateConfig(msa_rope_mode="rirope", msa_index_rope=True)


def test_nope_requires_nope_indexer():
    with pytest.raises(ValueError, match="requires msa_index_rope=False"):
        Olmo3MSALogGateConfig(msa_rope_mode="nope", msa_index_rope=True)


def test_position_modes_share_parameter_structure_and_weights():
    vanilla = MSALogGateForCausalLM(_cfg("vanilla_rope"))
    hope = MSALogGateForCausalLM(_cfg("hope"))
    rirope = MSALogGateForCausalLM(_cfg("rirope"))
    nope = MSALogGateForCausalLM(_cfg("nope"))
    vanilla_spec = {
        key: (tuple(value.shape), value.dtype)
        for key, value in vanilla.state_dict().items()
    }
    rirope_spec = {
        key: (tuple(value.shape), value.dtype)
        for key, value in rirope.state_dict().items()
    }
    hope_spec = {
        key: (tuple(value.shape), value.dtype)
        for key, value in hope.state_dict().items()
    }
    nope_spec = {
        key: (tuple(value.shape), value.dtype)
        for key, value in nope.state_dict().items()
    }
    assert rirope_spec == vanilla_spec
    assert hope_spec == vanilla_spec
    assert nope_spec == vanilla_spec
    hope.load_state_dict(vanilla.state_dict(), strict=True)
    rirope.load_state_dict(vanilla.state_dict(), strict=True)
    nope.load_state_dict(rirope.state_dict(), strict=True)


def test_grouped_wrapper_expands_only_selection_and_gate(monkeypatch):
    torch.manual_seed(0)
    q = torch.randn(16, 8, 4)
    k = torch.randn(16, 8, 4)
    v = torch.randn(16, 8, 4)
    q_idx = torch.randn(16, 2, 4, requires_grad=True)
    k_idx = torch.randn(16, 1, 4, requires_grad=True)
    cu = torch.tensor([0, 16], dtype=torch.int32)
    compact_idx = torch.tensor(
        [[[0, 1]] * 16, [[1, 0]] * 16], dtype=torch.int32
    )
    compact_val = torch.linspace(-1.0, 1.0, 64).reshape(2, 16, 2)
    calls = []

    def fake_indexer(*args, **kwargs):
        calls.append(("indexer", args, kwargs))
        return SimpleNamespace(idx=compact_idx, val=compact_val)

    def fake_transform(val, idx, transform):
        calls.append(("transform", val, idx, transform))
        return val + 0.25

    def fake_attention(q_arg, k_arg, v_arg, cu_q, cu_k, **kwargs):
        calls.append(("attention", q_arg, k_arg, v_arg, cu_q, cu_k, kwargs))
        torch.testing.assert_close(
            kwargs["q2k_idx"], compact_idx.repeat_interleave(4, dim=0)
        )
        torch.testing.assert_close(
            kwargs["q2k_val"],
            (compact_val + 0.25).repeat_interleave(4, dim=0),
        )
        assert kwargs["rope_inv_freqs"] is None
        return q_arg + 3.0

    msa_module = importlib.import_module("model.olmo3_msa_loggate.msa_attention")
    monkeypatch.setattr(msa_module, "msa_block_indexer", fake_indexer)
    monkeypatch.setattr(msa_module, "indexer_score_transform", fake_transform)
    monkeypatch.setattr(msa_module, "bsa_attn_cute", fake_attention)

    out = _grouped_minimax_sparse_attention(
        q,
        k,
        v,
        q_idx,
        k_idx,
        cu,
        cu,
        16,
        16,
        topk=1,
        score_transform="logsoftmax-ps",
    )
    torch.testing.assert_close(out, q + 3.0)
    assert [call[0] for call in calls] == ["indexer", "transform", "attention"]
    indexer_args, indexer_kwargs = calls[0][1], calls[0][2]
    assert indexer_args[:5] == (q_idx, k_idx, cu, cu, 16)
    assert indexer_kwargs["val_dtype"] is torch.float32
    assert indexer_kwargs["max_seqlen_k"] == 16


def test_grouped_wrapper_rejects_non_divisible_head_counts():
    q = torch.empty(1, 4, 64)
    k = torch.empty(1, 8, 64)
    v = torch.empty(1, 8, 64)
    q_idx = torch.empty(1, 3, 64)
    k_idx = torch.empty(1, 1, 64)
    cu = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="must divide kv_head_num"):
        _grouped_minimax_sparse_attention(
            q, k, v, q_idx, k_idx, cu, cu, 1, 1
        )


@torch.no_grad()
def test_rirope_routes_raw_qk_nope_indexer_and_shared_inv_freq(monkeypatch):
    cfg = _cfg("rirope")
    model = MSALogGateForCausalLM(cfg).to("cuda", torch.bfloat16).eval()
    layer = model.model.layers[1].self_attn
    assert layer._rotary_emb_ref == (model.model.rotary_emb,)

    hidden_states = torch.randn(
        1, 256, cfg.hidden_size, device="cuda", dtype=torch.bfloat16
    )
    position_ids = torch.arange(256, device="cuda").unsqueeze(0)
    position_embeddings = model.model.rotary_emb(hidden_states, position_ids)

    expected_q = layer.q_proj(hidden_states)
    expected_k = layer.k_proj(hidden_states)
    if layer.layerwise_qk_norm:
        expected_q, expected_k = layer.q_norm(expected_q), layer.k_norm(expected_k)
    expected_q = expected_q.view(1, 256, layer.h_q, layer.head_dim)
    expected_k = expected_k.view(1, 256, layer.h_kv, layer.head_dim)
    if not layer.layerwise_qk_norm:
        expected_q, expected_k = layer.q_norm(expected_q), layer.k_norm(expected_k)

    expected_q_idx = layer.indexer.q_norm(
        layer.indexer.q_proj(hidden_states).view(
            1, 256, layer.indexer.n_heads, layer.indexer.d_idx
        )
    )
    expected_k_idx = layer.indexer.k_norm(
        layer.indexer.k_proj(hidden_states).view(
            1, 256, 1, layer.indexer.d_idx
        )
    )

    captured = {}

    def fake_msa(q, k, v, q_idx, k_idx, *args, **kwargs):
        captured.update(q=q, k=k, q_idx=q_idx, k_idx=k_idx, kwargs=kwargs)
        return torch.zeros_like(q)

    msa_module = importlib.import_module("model.olmo3_msa_loggate.msa_attention")
    monkeypatch.setattr(layer, "msa_func", fake_msa)
    monkeypatch.setattr(
        msa_module,
        "apply_rotary_pos_emb",
        lambda *_args, **_kwargs: pytest.fail(
            "RiRoPE mode must not pre-rotate attention or indexer Q/K"
        ),
    )

    layer(
        hidden_states,
        position_embeddings=position_embeddings,
        cu_seq_lens_q=torch.tensor([0, 256], device="cuda", dtype=torch.int32),
        cu_seq_lens_k=torch.tensor([0, 256], device="cuda", dtype=torch.int32),
        max_length_q=256,
        max_length_k=256,
    )

    torch.testing.assert_close(captured["q"], expected_q[0])
    torch.testing.assert_close(captured["k"], expected_k[0])
    torch.testing.assert_close(captured["q_idx"], expected_q_idx[0])
    torch.testing.assert_close(captured["k_idx"], expected_k_idx[0])
    inv_freq = captured["kwargs"]["rirope_inv_freqs"]
    assert inv_freq.dtype == torch.float32
    assert inv_freq.shape == (cfg.head_dim // 2,)
    expected_inv_freq, _ = type(model.model.rotary_emb).compute_default_rope_parameters(
        cfg, device=inv_freq.device
    )
    torch.testing.assert_close(inv_freq, expected_inv_freq)


@torch.no_grad()
def test_nope_routes_raw_main_and_index_qk_without_inv_freq(monkeypatch):
    cfg = _cfg("nope")
    model = MSALogGateForCausalLM(cfg).to("cuda", torch.bfloat16).eval()
    layer = model.model.layers[1].self_attn

    hidden_states = torch.randn(
        1, 256, cfg.hidden_size, device="cuda", dtype=torch.bfloat16
    )
    position_ids = torch.arange(256, device="cuda").unsqueeze(0)
    position_embeddings = model.model.rotary_emb(hidden_states, position_ids)

    expected_q = layer.q_proj(hidden_states)
    expected_k = layer.k_proj(hidden_states)
    if layer.layerwise_qk_norm:
        expected_q, expected_k = layer.q_norm(expected_q), layer.k_norm(expected_k)
    expected_q = expected_q.view(1, 256, layer.h_q, layer.head_dim)
    expected_k = expected_k.view(1, 256, layer.h_kv, layer.head_dim)
    if not layer.layerwise_qk_norm:
        expected_q, expected_k = layer.q_norm(expected_q), layer.k_norm(expected_k)

    expected_q_idx = layer.indexer.q_norm(
        layer.indexer.q_proj(hidden_states).view(
            1, 256, layer.indexer.n_heads, layer.indexer.d_idx
        )
    )
    expected_k_idx = layer.indexer.k_norm(
        layer.indexer.k_proj(hidden_states).view(
            1, 256, 1, layer.indexer.d_idx
        )
    )

    captured = {}

    def fake_msa(q, k, v, q_idx, k_idx, *args, **kwargs):
        captured.update(q=q, k=k, q_idx=q_idx, k_idx=k_idx, kwargs=kwargs)
        return torch.zeros_like(q)

    msa_module = importlib.import_module("model.olmo3_msa_loggate.msa_attention")
    monkeypatch.setattr(layer, "msa_func", fake_msa)
    monkeypatch.setattr(
        layer,
        "_get_rirope_inv_freqs",
        lambda *_args, **_kwargs: pytest.fail(
            "NoPE mode must not construct or pass RiRoPE inverse frequencies"
        ),
    )
    monkeypatch.setattr(
        msa_module,
        "apply_rotary_pos_emb",
        lambda *_args, **_kwargs: pytest.fail(
            "NoPE mode must not rotate attention or indexer Q/K"
        ),
    )

    layer(
        hidden_states,
        position_embeddings=position_embeddings,
        cu_seq_lens_q=torch.tensor([0, 256], device="cuda", dtype=torch.int32),
        cu_seq_lens_k=torch.tensor([0, 256], device="cuda", dtype=torch.int32),
        max_length_q=256,
        max_length_k=256,
    )

    torch.testing.assert_close(captured["q"], expected_q[0])
    torch.testing.assert_close(captured["k"], expected_k[0])
    torch.testing.assert_close(captured["q_idx"], expected_q_idx[0])
    torch.testing.assert_close(captured["k_idx"], expected_k_idx[0])
    assert captured["kwargs"]["rirope_inv_freqs"] is None




@pytest.mark.parametrize(
    "msa_rope_mode", ["vanilla_rope", "yarn", "hope", "rirope", "nope"]
)
@pytest.mark.parametrize("gradient_checkpointing", [False, True])
def test_forward_backward_g8_and_backbone_gradient(
    gradient_checkpointing, msa_rope_mode
):
    torch.manual_seed(0)
    cfg = _cfg(msa_rope_mode)
    m = MSALogGateForCausalLM(cfg).to("cuda", torch.bfloat16).train()
    if gradient_checkpointing:
        m.gradient_checkpointing_enable()
    layer = m.model.layers[1].self_attn
    indexer_input_grads = []
    handle = layer.indexer.register_full_backward_hook(
        lambda _module, grad_input, _grad_output: indexer_input_grads.append(
            grad_input[0].detach()
        )
    )
    ids = torch.randint(2, cfg.vocab_size, (1, 512), device="cuda")
    out = m(input_ids=ids, use_cache=False)
    assert torch.isfinite(out.logits).all()
    out.logits.float().square().mean().backward()

    for parameter in (
        layer.indexer.q_proj.weight,
        layer.indexer.k_proj.weight,
        m.model.embed_tokens.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.float().norm().item() > 0.0
    assert indexer_input_grads
    assert torch.isfinite(indexer_input_grads[-1]).all()
    assert indexer_input_grads[-1].float().norm().item() > 0.0
    handle.remove()


@pytest.mark.parametrize(
    "msa_rope_mode", ["vanilla_rope", "yarn", "hope", "rirope", "nope"]
)
@torch.no_grad()
def test_packed_documents_are_isolated(msa_rope_mode):
    torch.manual_seed(1)
    cfg = _cfg(msa_rope_mode)
    m = MSALogGateForCausalLM(cfg).to("cuda", torch.bfloat16).eval()
    a, b = 257, 255
    ids_a1 = torch.randint(2, cfg.vocab_size, (1, a), device="cuda")
    ids_a2 = torch.randint(2, cfg.vocab_size, (1, a), device="cuda")
    ids_b = torch.randint(2, cfg.vocab_size, (1, b), device="cuda")
    positions = torch.cat(
        [torch.arange(a, device="cuda"), torch.arange(b, device="cuda")]
    ).unsqueeze(0)
    h1 = m(
        input_ids=torch.cat([ids_a1, ids_b], dim=1),
        position_ids=positions,
        output_hidden_states=True,
        use_cache=False,
    ).hidden_states[-1]
    h2 = m(
        input_ids=torch.cat([ids_a2, ids_b], dim=1),
        position_ids=positions,
        output_hidden_states=True,
        use_cache=False,
    ).hidden_states[-1]
    torch.testing.assert_close(h1[:, a:], h2[:, a:], rtol=3e-2, atol=3e-2)


@torch.no_grad()
def test_cache_prefill_is_supported():
    cfg = _cfg()
    cfg.use_cache = True
    m = MSALogGateForCausalLM(cfg).to("cuda", torch.bfloat16).eval()
    ids = torch.randint(2, cfg.vocab_size, (1, 128), device="cuda")
    out = m(input_ids=ids, use_cache=True, logits_to_keep=1)
    assert out.past_key_values is not None
    assert out.past_key_values.get_seq_length() == ids.shape[1]
    assert torch.isfinite(out.logits).all()


def test_stock_transformers_loss_path():
    cfg = _cfg()
    m = MSALogGateForCausalLM(cfg).to("cuda", torch.bfloat16).train()
    ids = torch.randint(2, cfg.vocab_size, (1, 256), device="cuda")
    out = m(input_ids=ids, labels=ids, use_cache=False)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.logits is not None and torch.isfinite(out.logits).all()
