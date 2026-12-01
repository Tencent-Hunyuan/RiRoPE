"""OlmoDualRope modeling — OLMo3 with per-layer-type RoPE.

Reuses every stock ``Olmo3`` building block (RMSNorm / MLP / Attention /
DecoderLayer / ForCausalLM head) unchanged. The only architectural change is the
rotary embedding: instead of one global ``Olmo3RotaryEmbedding`` shared by all
layers, we build **one rotary embedding per layer_type** and dispatch by each
layer's ``attention_type`` — so ``full_attention`` layers get YaRN-scaled RoPE
while ``sliding_attention`` layers keep the original (un-scaled) RoPE. This is
the Olmo3 Stage-3 recipe ("YaRN only on full-attention layers").

Structure mirrors ``Gemma3`` (which already ships this per-layer-type rotary
pattern in transformers): ``OlmoDualRopeRotaryEmbedding`` registers a
``{layer_type}_inv_freq`` + ``{layer_type}_attention_scaling`` per type and its
``forward(x, position_ids, layer_type)`` returns that type's (cos, sin);
``OlmoDualRopeModel.forward`` precomputes a ``{layer_type: (cos, sin)}`` map and
hands each decoder layer the embedding for its own attention_type.

Weights are identical to stock OLMo3 (RoPE is not parameterized), so an OLMo3
checkpoint (e.g. the 8k ``stage1-*`` revision) loads directly.
"""

from collections.abc import Callable
from functools import partial
from typing import Optional

import torch
import torch.nn as nn

from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.processing_utils import Unpack
from transformers.utils import auto_docstring, can_return_tuple, logging
from transformers.utils.generic import TransformersKwargs, maybe_autocast, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from transformers.models.olmo3.modeling_olmo3 import (
    Olmo3DecoderLayer,
    Olmo3ForCausalLM,
    Olmo3Model,
    Olmo3PreTrainedModel,
    Olmo3RMSNorm,
)

from .configuration import OlmoDualRopeConfig


logger = logging.get_logger(__name__)


def _prepare_dual_rope_mask_mapping(
    self,
    attention_mask,
    inputs_embeds,
    cache_position,
    past_key_values,
    position_ids,
):
    """Build the full/sliding masks for one direct or cached forward."""
    mask_kwargs = {
        "config": self.config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache_position": cache_position,
        "past_key_values": past_key_values,
        "position_ids": position_ids,
    }
    return {
        "full_attention": create_causal_mask(**mask_kwargs),
        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
    }


def _dense_chunked_prefill(
    self,
    *,
    inputs_embeds,
    position_ids,
    cache_position,
    past_key_values,
    position_embeddings,
    use_cache,
    layer_kwargs,
    chunk_size,
    hidden_to_keep,
) -> BaseModelOutputWithPast:
    """Prefill one fresh unpadded prompt in cache-carrying dense chunks.

    The final KV cache is identical in layout to ordinary OLMo3 generation:
    full-attention layers retain the whole prefix and sliding layers retain
    their configured window. Only the query rows processed by one forward are
    bounded by ``chunk_size``, reducing transient attention/MLP activations.
    """
    caller_use_cache = use_cache
    if past_key_values is None:
        past_key_values = DynamicCache(config=self.config)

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
        chunk_mask_mapping = _prepare_dual_rope_mask_mapping(
            self,
            None,
            chunk_hidden,
            chunk_cache_position,
            past_key_values,
            chunk_position_ids,
        )

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            attention_type = decoder_layer.self_attn.attention_type
            chunk_hidden = decoder_layer(
                chunk_hidden,
                attention_mask=chunk_mask_mapping[attention_type],
                position_ids=chunk_position_ids,
                past_key_values=past_key_values,
                cache_position=chunk_cache_position,
                position_embeddings=chunk_position_embeddings[attention_type],
                **layer_kwargs,
            )
        # Generation sets logits_to_keep=1. Retain only the hidden rows needed
        # by the LM head instead of concatenating all ~64K rows after prefill.
        # logits_to_keep=0 preserves the ordinary full-output contract.
        if end > keep_start:
            hidden_chunks.append(self.norm(chunk_hidden[:, max(keep_start - start, 0) :, :]))

    return BaseModelOutputWithPast(
        last_hidden_state=torch.cat(hidden_chunks, dim=1),
        past_key_values=past_key_values if caller_use_cache else None,
        hidden_states=None,
        attentions=None,
    )


class OlmoDualRopeRotaryEmbedding(nn.Module):
    """Per-layer-type rotary embedding (à la Gemma3RotaryEmbedding).

    Builds one (inv_freq, attention_scaling) pair per unique ``layer_type`` in
    ``config.layer_types``, reading that type's params from
    ``config.rope_parameters[layer_type]``. ``forward`` is passed ``layer_type``
    and returns that type's (cos, sin).
    """

    def __init__(self, config: OlmoDualRopeConfig, device=None):
        super().__init__()
        self.config = config
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.layer_types = list(set(config.layer_types))
        self.rope_type = {}
        for layer_type in self.layer_types:
            rope_params = self.config.rope_parameters[layer_type]
            if rope_params is None:
                continue
            self.rope_type[layer_type] = rope_params["rope_type"]
            # "default" rope has no entry in ROPE_INIT_FUNCTIONS (that registry
            # holds only the scaled variants); use our layer-type-aware default
            # compute. Scaled types (yarn/linear/…) come from the registry and
            # already read their params from config.rope_parameters[layer_type].
            if self.rope_type[layer_type] == "default":
                rope_init_fn = self._compute_default_rope_parameters
            else:
                rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type[layer_type]]
            inv_freq, attention_scaling = rope_init_fn(self.config, device, layer_type=layer_type)
            self.register_buffer(f"{layer_type}_inv_freq", inv_freq, persistent=False)
            self.register_buffer(f"{layer_type}_original_inv_freq", inv_freq.clone(), persistent=False)
            setattr(self, f"{layer_type}_attention_scaling", attention_scaling)

    def _apply(self, fn, recurse=True):
        # Keep frequency buffers in FP32 across model dtype/device conversions.
        # Preserve dynamic-RoPE state too: casting to BF16 and back loses bits.
        frequencies = {name: value for name, value in self._buffers.items()
                       if name.endswith("inv_freq") and value.device.type != "meta"}
        super()._apply(fn, recurse=recurse)
        for name, value in frequencies.items():
            self._buffers[name] = value.to(device=self._buffers[name].device, dtype=torch.float32)
        return self

    @staticmethod
    def _compute_default_rope_parameters(config, device=None, seq_len=None, layer_type=None):
        """Un-scaled RoPE inv_freq, reading rope_theta from the per-layer dict."""
        base = config.rope_parameters[layer_type]["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        attention_factor = 1.0
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, attention_factor

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids, layer_type=None):
        inv_freq = getattr(self, f"{layer_type}_inv_freq")
        attention_scaling = getattr(self, f"{layer_type}_attention_scaling")

        inv_freq_expanded = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * attention_scaling
            sin = emb.sin() * attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class OlmoDualRopePreTrainedModel(Olmo3PreTrainedModel):
    config: OlmoDualRopeConfig

    def _init_weights(self, module):
        """Re-materialize per-layer-type rotary buffers after meta-init.

        transformers' base ``_init_weights`` recomputes a rotary module's
        ``inv_freq`` only when the module exposes single ``inv_freq`` /
        ``original_inv_freq`` buffers and a scalar ``rope_type``
        (``modeling_utils.py`` ~L2298). Our Gemma3-style rotary instead holds
        one ``{layer_type}_inv_freq`` per type and a ``rope_type`` *dict*, so it
        does not match — under veomni's meta-init + ``no_init_weights`` load the
        non-persistent buffers would be left as uninitialized (garbage/NaN)
        memory. Recompute them here; defer everything else to the base.
        """
        if isinstance(module, OlmoDualRopeRotaryEmbedding):
            for layer_type in module.layer_types:
                rope_type = module.rope_type.get(layer_type)
                if rope_type is None:
                    continue
                if rope_type == "default":
                    rope_fn = module._compute_default_rope_parameters
                else:
                    rope_fn = ROPE_INIT_FUNCTIONS[rope_type]
                inv_freq, _ = rope_fn(module.config, layer_type=layer_type)
                inv_freq = inv_freq.to(getattr(module, f"{layer_type}_inv_freq").device)
                with torch.no_grad():
                    getattr(module, f"{layer_type}_inv_freq").copy_(inv_freq)
                    getattr(module, f"{layer_type}_original_inv_freq").copy_(inv_freq)
            return
        super()._init_weights(module)


@auto_docstring
class OlmoDualRopeModel(Olmo3Model, OlmoDualRopePreTrainedModel):
    """OLMo3 backbone with per-layer-type rotary embedding.

    Identical to ``Olmo3Model`` except ``self.rotary_emb`` is the dual-rope
    module and ``forward`` computes a per-layer-type position-embedding map,
    dispatching each layer its own (cos, sin) by ``attention_type``.
    """

    config: OlmoDualRopeConfig

    def __init__(self, config: OlmoDualRopeConfig):
        # NOTE: we cannot call Olmo3Model.__init__ — it constructs the stock
        # Olmo3RotaryEmbedding, which reads config.rope_parameters["rope_type"]
        # at the top level and KeyErrors on our per-layer-type dict. Build the
        # backbone directly (same modules as Olmo3Model) and use the dual-rope
        # rotary. Skip straight to PreTrainedModel init.
        OlmoDualRopePreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Olmo3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Olmo3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = OlmoDualRopeRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        chunk_prefill_hidden_to_keep = int(
            kwargs.pop("chunk_prefill_hidden_to_keep", 0) or 0
        )
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        incoming_past_key_values = past_key_values
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        hidden_states = inputs_embeds

        # Per-layer-type rotary: precompute one (cos, sin) per attention_type,
        # then hand each layer the embedding matching its own attention_type.
        position_embeddings = {
            layer_type: self.rotary_emb(hidden_states, position_ids, layer_type)
            for layer_type in set(self.config.layer_types)
        }

        # Model-internal dense chunked prefill for OLMES/HF generation. It is
        # deliberately restricted to a fresh, batch-1, unpadded prompt with
        # ordinary contiguous positions. Unsupported inputs retain the exact
        # historical one-shot path rather than silently changing semantics.
        chunk_prefill_threshold = int(
            getattr(self.config, "chunk_prefill_threshold", 0) or 0
        )
        chunk_prefill_size = int(
            getattr(self.config, "chunk_prefill_size", 4096) or 0
        )
        seq_len = hidden_states.shape[1]
        is_fresh_prompt = (
            incoming_past_key_values is None
            or incoming_past_key_values.get_seq_length() == 0
        )
        output_hidden_states = bool(kwargs.get("output_hidden_states", False))
        output_attentions = bool(kwargs.get("output_attentions", False))
        all_ones_mask = attention_mask is None or (
            isinstance(attention_mask, torch.Tensor)
            and attention_mask.ndim == 2
            and attention_mask.shape == (1, seq_len)
            and bool(attention_mask.bool().all())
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
        should_chunk_prefill = (
            not self.training
            and hidden_states.shape[0] == 1
            and use_cache
            and chunk_prefill_threshold > 0
            and seq_len > chunk_prefill_threshold
            and is_fresh_prompt
            and all_ones_mask
            and contiguous_positions
            and not isinstance(attention_mask, dict)
            and not output_hidden_states
            and not output_attentions
        )
        if should_chunk_prefill:
            if chunk_prefill_size <= 0:
                raise ValueError(
                    "chunk_prefill_size must be positive when chunked prefill is enabled"
                )
            logger.warning_once(
                "[olmo3_dual_rope] enabling dense chunked prefill: "
                f"seq_len={seq_len}, chunk_prefill_size={chunk_prefill_size}"
            )
            return _dense_chunked_prefill(
                self,
                inputs_embeds=hidden_states,
                position_ids=position_ids,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_embeddings=position_embeddings,
                use_cache=use_cache,
                layer_kwargs=kwargs,
                chunk_size=chunk_prefill_size,
                hidden_to_keep=int(chunk_prefill_hidden_to_keep or 0),
            )

        # Build a one-shot mask only after the chunk-prefill gate. For eager or
        # SDPA attention this avoids constructing a full-sequence mask before
        # chunking has a chance to bound the query length.
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            causal_mask_mapping = _prepare_dual_rope_mask_mapping(
                self,
                attention_mask,
                hidden_states,
                cache_position,
                past_key_values,
                position_ids,
            )

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            attention_type = decoder_layer.self_attn.attention_type
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[attention_type],
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings[attention_type],
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


@auto_docstring
class OlmoDualRopeForCausalLM(Olmo3ForCausalLM, OlmoDualRopePreTrainedModel):
    """Causal-LM head over ``OlmoDualRopeModel``.

    ``forward`` mirrors veomni's patched-Qwen3 loss path: when a non-eager
    cross-entropy kernel is installed (veomni's fused-liger CE), it passes
    ``hidden_states`` + ``weights=self.lm_head.weight`` into the loss so the
    projection happens inside the kernel (avoids materializing the full
    [seq, 100k-vocab] logits at 64k). Stock Olmo3's forward does not forward
    those, so the fused kernel would receive None and raise — hence the override.
    """

    config: OlmoDualRopeConfig

    def __init__(self, config: OlmoDualRopeConfig):
        # Olmo3PreTrainedModel.__init__ path; then build our backbone + head.
        OlmoDualRopePreTrainedModel.__init__(self, config)
        self.model = OlmoDualRopeModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            chunk_prefill_hidden_to_keep=(
                logits_to_keep if labels is None and isinstance(logits_to_keep, int) else 0
            ),
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep

        loss = None
        logits = None
        if labels is not None:
            # veomni patches transformers' ForCausalLMLoss into self.loss_function
            # (via LOSS_MAPPING). That patched loss:
            #   * returns a 3-tuple (loss, logits, aux) rather than a scalar;
            #   * when the bound CE kernel is fused-liger, it does the lm_head
            #     projection INSIDE the kernel, so it needs hidden_states +
            #     weights and returns logits=None (avoids materializing the full
            #     [seq, vocab] logits — critical at 64k × 100k-vocab).
            loss_function = self.loss_function
            loss_impl = loss_function.func if isinstance(loss_function, partial) else loss_function
            if getattr(loss_impl, "__module__", "").startswith("transformers."):
                # Stock HF loss consumes logits; VeOmni performs the projection
                # inside fused linear CE and consumes hidden states instead.
                logits = self.lm_head(hidden_states)
            result = loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                hidden_states=hidden_states,
                weights=self.lm_head.weight,
                **kwargs,
            )
            if isinstance(result, tuple):
                loss, logits = result[0], result[1]
            else:
                loss = result
        else:
            logits = self.lm_head(hidden_states[:, slice_indices, :])

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "OlmoDualRopeForCausalLM",
    "OlmoDualRopeModel",
    "OlmoDualRopePreTrainedModel",
]
