"""MSA-specific forward helpers layered on top of Transformers OLMo3."""

from __future__ import annotations

from functools import partial

from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

def prepare_causal_mask_mapping(
    self,
    attention_mask,
    inputs_embeds,
    cache_position,
    past_key_values,
    position_ids,
):
    """Build the full/sliding mask mapping consumed by OLMo3 decoder layers."""
    if isinstance(attention_mask, dict):
        return attention_mask
    mapping = {
        "full_attention": create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
    }
    if "sliding_attention" in self.config.layer_types:
        mapping["sliding_attention"] = create_sliding_window_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
    return mapping


def msa_causal_lm_forward(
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
    logits_to_keep=0,
    **kwargs,
) -> CausalLMOutputWithPast:
    """OLMo3 LM wrapper retaining VeOmni's fused linear-CE training path."""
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

    outputs: BaseModelOutputWithPast = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        cache_position=cache_position,
        chunk_prefill_hidden_to_keep=(
            logits_to_keep if labels is None and isinstance(logits_to_keep, int) else 0
        ),
        **kwargs,
    )

    slice_indices = (
        slice(-logits_to_keep, None)
        if isinstance(logits_to_keep, int)
        else logits_to_keep
    )
    hidden_states = outputs.last_hidden_state
    if labels is None:
        hidden_states = hidden_states[:, slice_indices, :]

    loss = None
    logits = None
    if labels is not None:
        loss_function = self.loss_function
        loss_impl = (
            loss_function.func if isinstance(loss_function, partial) else loss_function
        )
        is_stock_transformers_loss = getattr(
            loss_impl, "__module__", ""
        ).startswith("transformers.")
        if is_stock_transformers_loss:
            # Standalone HF use has no VeOmni fused-linear CE installed, so
            # follow stock Olmo3 and materialize logits before computing loss.
            logits = self.lm_head(hidden_states)
            result = loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.vocab_size,
                **kwargs,
            )
        else:
            # Production VeOmni binds a fused linear CE implementation that
            # consumes hidden states + lm_head weights without materializing
            # the full [tokens, vocab] logits tensor.
            result = loss_function(
                logits=None,
                labels=labels,
                vocab_size=self.vocab_size,
                hidden_states=hidden_states,
                weights=self.lm_head.weight,
                **kwargs,
            )
        if isinstance(result, tuple):
            loss, logits = result[0], result[1]
        else:
            loss = result
    else:
        logits = self.lm_head(hidden_states)

    return CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
    )


__all__ = ["msa_causal_lm_forward", "prepare_causal_mask_mapping"]
