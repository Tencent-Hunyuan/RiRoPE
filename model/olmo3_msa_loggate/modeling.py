"""OLMo3 backbone with MSA LogGate on native full-attention layers."""

import warnings
from typing import Union

import torch
from torch import nn
from transformers.cache_utils import (
    Cache,
    DynamicCache,
    DynamicLayer,
    DynamicSlidingWindowLayer,
)
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.olmo3.modeling_olmo3 import (
    Olmo3Attention,
    Olmo3DecoderLayer,
    Olmo3ForCausalLM,
    Olmo3Model,
    Olmo3PreTrainedModel,
    Olmo3RMSNorm,
    Olmo3RotaryEmbedding,
)
from transformers.processing_utils import Unpack

from .packing import prepare_fa_kwargs_from_position_ids

from .configuration import Olmo3MSALogGateConfig
from .modeling_utils import (
    msa_causal_lm_forward,
    prepare_causal_mask_mapping,
)
from .msa_attention import MSALogGateAttention
from .rotary_embedding import Olmo3MSAPerLayerRotaryEmbedding


def _ensure_msa_dynamic_cache(self, past_key_values):
    """Create/extend the two-bank cache used by MSA generation.

    Layout:
      [0, N)   main attention K/V for every decoder layer;
      [N, 2N)  indexer K for MSA layers (non-MSA slots stay empty).
    """
    if past_key_values is None:
        past_key_values = DynamicCache()
    if not isinstance(past_key_values, DynamicCache):
        raise ValueError(
            "olmo3_msa_loggate currently supports DynamicCache only; got "
            f"{type(past_key_values).__name__}"
        )

    n_layers = self.config.num_hidden_layers
    while len(past_key_values.layers) < 2 * n_layers:
        idx = len(past_key_values.layers)
        if idx < n_layers and self.config.layer_types[idx] == "sliding_attention":
            past_key_values.layers.append(
                DynamicSlidingWindowLayer(self.config.sliding_window)
            )
        else:
            past_key_values.layers.append(DynamicLayer())
    return past_key_values


def _msa_chunked_prefill(
    self,
    *,
    inputs_embeds,
    position_ids,
    cache_position,
    past_key_values,
    position_embeddings,
    use_cache,
    flash_attn_kwargs,
    chunk_size,
    hidden_to_keep,
) -> BaseModelOutputWithPast:
    """Run a fresh unpadded prompt in cache-carrying token chunks."""
    caller_use_cache = use_cache
    past_key_values = _ensure_msa_dynamic_cache(self, past_key_values)
    hidden_chunks = []
    seq_len = inputs_embeds.shape[1]
    keep_start = 0 if hidden_to_keep <= 0 else max(seq_len - hidden_to_keep, 0)

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        chunk_hidden = inputs_embeds[:, start:end, :]
        chunk_position_ids = position_ids[:, start:end]
        chunk_cache_position = cache_position[start:end]
        chunk_position_embeddings = {
            layer_type: (
                cos[:, start:end, :],
                sin[:, start:end, :],
            )
            for layer_type, (cos, sin) in position_embeddings.items()
        }
        chunk_mask_mapping = prepare_causal_mask_mapping(
            self,
            None,
            chunk_hidden,
            chunk_cache_position,
            past_key_values,
            chunk_position_ids,
        )

        for layer_idx, decoder_layer in enumerate(
            self.layers[: self.config.num_hidden_layers]
        ):
            attention_type = self.config.layer_types[layer_idx]
            chunk_hidden = decoder_layer(
                chunk_hidden,
                attention_mask=chunk_mask_mapping.get(
                    attention_type, chunk_mask_mapping["full_attention"]
                ),
                position_ids=chunk_position_ids,
                past_key_values=past_key_values,
                output_attentions=False,
                use_cache=True,
                cache_position=chunk_cache_position,
                position_embeddings=chunk_position_embeddings[attention_type],
                **flash_attn_kwargs,
            )
        if end > keep_start:
            hidden_chunks.append(self.norm(chunk_hidden[:, max(keep_start - start, 0) :, :]))

    return BaseModelOutputWithPast(
        last_hidden_state=torch.cat(hidden_chunks, dim=1),
        past_key_values=past_key_values if caller_use_cache else None,
        hidden_states=None,
        attentions=None,
    )


class Olmo3MSALogGatePreTrainedModel(Olmo3PreTrainedModel):
    config_class = Olmo3MSALogGateConfig

    def _init_weights(self, module):
        """Rebuild local per-layer RoPE buffers after meta initialization."""
        if isinstance(module, Olmo3MSAPerLayerRotaryEmbedding):
            for layer_type in module.layer_types:
                rope_type = module.rope_type[layer_type]
                target = getattr(module, f"{layer_type}_inv_freq")
                inv_freq, _ = module._compute_parameters(
                    layer_type, rope_type, device=target.device
                )
                with torch.no_grad():
                    target.copy_(inv_freq)
                    getattr(
                        module, f"{layer_type}_original_inv_freq"
                    ).copy_(inv_freq)
            return
        super()._init_weights(module)


class MSALogGateModel(Olmo3Model, Olmo3MSALogGatePreTrainedModel):
    config_class = Olmo3MSALogGateConfig

    def __init__(self, config: Olmo3MSALogGateConfig):
        Olmo3MSALogGatePreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )

        self.layers = nn.ModuleList(
            [
                Olmo3DecoderLayer(config, i)
                for i in range(config.num_hidden_layers)
            ]
        )
        for layer_idx, layer in enumerate(self.layers):
            if (
                config.replace_full_attention_with_msa
                and config.layer_types[layer_idx] == "full_attention"
            ):
                layer.self_attn = MSALogGateAttention(config, layer_idx)
        self.norm = Olmo3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Historical Stage-2 configs share one ordinary RoPE table. YaRN and
        # HoPE configs carry per-layer parameters so only MSA layers change;
        # bounded sliding-attention layers retain ordinary RoPE.
        if config.uses_per_layer_rope:
            self.rotary_emb = Olmo3MSAPerLayerRotaryEmbedding(config=config)
        else:
            self.rotary_emb = Olmo3RotaryEmbedding(config=config)
        for layer in self.layers:
            if isinstance(layer.self_attn, MSALogGateAttention):
                layer.self_attn._bind_rotary_emb(self.rotary_emb)
        self.gradient_checkpointing = False
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        cache_position=None,
        chunk_prefill_hidden_to_keep=0,
        **flash_attn_kwargs,
    ) -> BaseModelOutputWithPast:
        output_attentions = (
            self.config.output_attentions
            if output_attentions is None
            else output_attentions
        )
        output_hidden_states = (
            self.config.output_hidden_states
            if output_hidden_states is None
            else output_hidden_states
        )
        use_cache = (
            self.config.use_cache or past_key_values is not None
            if use_cache is None
            else use_cache
        )
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if self.gradient_checkpointing and self.training and use_cache:
            warnings.warn(
                "use_cache=True is incompatible with gradient checkpointing during "
                "training; disabling the cache",
                stacklevel=2,
            )
            use_cache = False
        if past_key_values is not None and not use_cache:
            raise ValueError("past_key_values requires use_cache=True")
        if past_key_values is not None and not isinstance(past_key_values, Cache):
            raise ValueError(
                "past_key_values must be a transformers Cache instance or None"
            )
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.shape[0] != 1:
            raise ValueError("olmo3_msa_loggate supports batch_size=1 only")
        if output_attentions:
            raise NotImplementedError(
                "olmo3_msa_loggate v1 does not return attention matrices"
            )
        if isinstance(attention_mask, torch.Tensor) and not bool(
            attention_mask.bool().all()
        ):
            raise ValueError(
                "olmo3_msa_loggate cached inference supports one unpadded sequence; "
                "attention_mask must not contain zeroes"
            )

        seq_len = inputs_embeds.shape[1]
        incoming_past_key_values = past_key_values
        if use_cache:
            past_key_values = _ensure_msa_dynamic_cache(self, past_key_values)
        past_seen_tokens = (
            past_key_values.get_seq_length() if past_key_values is not None else 0
        )
        if cache_position is None:
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + seq_len,
                device=inputs_embeds.device,
            )
        elif use_cache:
            expected_cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + seq_len,
                device=cache_position.device,
                dtype=cache_position.dtype,
            )
            if not torch.equal(cache_position, expected_cache_position):
                raise ValueError(
                    "cached MSA inference requires contiguous cache_position; expected "
                    f"[{past_seen_tokens}, {past_seen_tokens + seq_len})"
                )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        elif use_cache and (
            position_ids.shape != (1, seq_len)
            or not torch.equal(position_ids[0], cache_position)
        ):
            raise ValueError(
                "cached MSA inference requires position_ids to equal cache_position "
                "for its single unpadded sequence"
            )

        flash_attn_kwargs = dict(flash_attn_kwargs)
        if past_key_values is None:
            (real_cu_seqlens, _), (_, _) = prepare_fa_kwargs_from_position_ids(
                position_ids
            )
            cu = real_cu_seqlens.to(device=inputs_embeds.device, dtype=torch.int32)
            if int(cu[-1].item()) != seq_len:
                raise ValueError(
                    f"packed cu_seqlens ends at {int(cu[-1])}, expected {seq_len}"
                )
            max_len = int((cu[1:] - cu[:-1]).max().item())
            flash_attn_kwargs.update(
                {
                    "cu_seq_lens_q": cu,
                    "cu_seq_lens_k": cu,
                    "max_length_q": max_len,
                    "max_length_k": max_len,
                }
            )
        else:
            for name in (
                "cu_seq_lens_q",
                "cu_seq_lens_k",
                "max_length_q",
                "max_length_k",
            ):
                flash_attn_kwargs.pop(name, None)

        hidden_states = inputs_embeds
        if self.config.uses_per_layer_rope:
            position_embeddings = {
                layer_type: self.rotary_emb(
                    hidden_states, position_ids, layer_type=layer_type
                )
                for layer_type in set(self.config.layer_types)
            }
        else:
            shared_position_embeddings = self.rotary_emb(
                hidden_states, position_ids
            )
            position_embeddings = {
                layer_type: shared_position_embeddings
                for layer_type in set(self.config.layer_types)
            }
        if self.training:
            from veomni.distributed.parallel_state import get_parallel_state

            if get_parallel_state().sp_enabled:
                raise NotImplementedError("sequence parallelism is not supported")

        chunk_prefill_threshold = int(self.config.chunk_prefill_threshold or 0)
        chunk_prefill_size = int(self.config.chunk_prefill_size or 0)
        is_fresh_prompt = (
            incoming_past_key_values is None
            or incoming_past_key_values.get_seq_length() == 0
        )
        chunk_candidate = (
            not self.training
            and chunk_prefill_threshold > 0
            and seq_len > chunk_prefill_threshold
            and is_fresh_prompt
            and not output_hidden_states
            and not output_attentions
        )
        if chunk_candidate:
            all_ones_mask = attention_mask is None or (
                isinstance(attention_mask, torch.Tensor)
                and attention_mask.ndim == 2
                and attention_mask.shape == (1, seq_len)
            )
            contiguous_positions = (
                position_ids.shape == (1, seq_len)
                and cache_position.shape == (seq_len,)
                and torch.equal(
                    cache_position,
                    torch.arange(seq_len, device=cache_position.device),
                )
                and torch.equal(position_ids[0], cache_position)
            )
            if all_ones_mask and contiguous_positions:
                if chunk_prefill_size <= 0:
                    raise ValueError(
                        "chunk_prefill_size must be positive when chunked prefill is enabled"
                    )
                chunk_flash_attn_kwargs = {
                    key: value
                    for key, value in flash_attn_kwargs.items()
                    if key
                    not in {
                        "cu_seq_lens_q",
                        "cu_seq_lens_k",
                        "max_length_q",
                        "max_length_k",
                    }
                }
                return _msa_chunked_prefill(
                    self,
                    inputs_embeds=inputs_embeds,
                    position_ids=position_ids,
                    cache_position=cache_position,
                    past_key_values=past_key_values,
                    position_embeddings=position_embeddings,
                    use_cache=use_cache,
                    flash_attn_kwargs=chunk_flash_attn_kwargs,
                    chunk_size=chunk_prefill_size,
                    hidden_to_keep=int(chunk_prefill_hidden_to_keep or 0),
                )

        causal_mask_mapping = prepare_causal_mask_mapping(
            self,
            attention_mask,
            inputs_embeds,
            cache_position,
            past_key_values,
            position_ids,
        )

        all_hidden_states = () if output_hidden_states else None
        for layer_idx, decoder_layer in enumerate(
            self.layers[: self.config.num_hidden_layers]
        ):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            attention_type = self.config.layer_types[layer_idx]
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping.get(
                    attention_type, causal_mask_mapping["full_attention"]
                ),
                position_ids=position_ids,
                past_key_values=past_key_values,
                output_attentions=False,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings[attention_type],
                **flash_attn_kwargs,
            )

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=None,
        )


class MSALogGateForCausalLM(Olmo3ForCausalLM, Olmo3MSALogGatePreTrainedModel):
    config_class = Olmo3MSALogGateConfig

    def __init__(self, config, **kwargs):
        # Skip Olmo3ForCausalLM.__init__, which would construct a complete stock
        # backbone that is immediately replaced below.
        Olmo3MSALogGatePreTrainedModel.__init__(self, config)
        self.model = MSALogGateModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def set_decoder(self, decoder):
        # PreTrainedModel's generic setter does not replace a wrapper's
        # ``self.model`` when the base model is itself the current decoder.
        self.model = decoder

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        logits_to_keep=0,
        **kwargs,
    ):
        if isinstance(logits_to_keep, int) and logits_to_keep == 0:
            logits_to_keep = 1

        past_length = (
            past_key_values.get_seq_length()
            if isinstance(past_key_values, Cache)
            else 0
        )
        model_input_ids = input_ids[:, -1:] if past_length > 0 else input_ids
        model_inputs_embeds = inputs_embeds if past_length == 0 else None
        seq_len = (
            model_inputs_embeds.shape[1]
            if model_inputs_embeds is not None
            else model_input_ids.shape[1]
        )
        if cache_position is None or cache_position.numel() != seq_len:
            input_device = (
                model_inputs_embeds.device
                if model_inputs_embeds is not None
                else model_input_ids.device
            )
            cache_position = torch.arange(
                past_length, past_length + seq_len, device=input_device
            )
        if position_ids is None:
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 0)
                position_ids = position_ids[:, -seq_len:]
            else:
                position_ids = cache_position.unsqueeze(0)
        return {
            "input_ids": None if model_inputs_embeds is not None else model_input_ids,
            "inputs_embeds": model_inputs_embeds,
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "use_cache": use_cache,
            "attention_mask": attention_mask,
            "cache_position": cache_position,
            "logits_to_keep": logits_to_keep,
        }

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        cache_position=None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> CausalLMOutputWithPast:
        return msa_causal_lm_forward(
            self,
            input_ids,
            attention_mask,
            position_ids,
            past_key_values,
            inputs_embeds,
            labels,
            use_cache,
            output_attentions,
            output_hidden_states,
            cache_position,
            logits_to_keep,
            **kwargs,
        )


__all__ = [
    "MSALogGateForCausalLM",
    "MSALogGateModel",
    "Olmo3MSALogGatePreTrainedModel",
]
