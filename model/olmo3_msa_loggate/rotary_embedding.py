"""Self-contained per-layer-type rotary embedding for OLMo3 MSA LogGate."""

from __future__ import annotations

import math

import torch
from torch import nn
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.utils.generic import maybe_autocast

from .configuration import Olmo3MSALogGateConfig


def mask_hope_frequencies(
    inv_freq: torch.Tensor, *, context_length: int, period_multiplier: float
) -> torch.Tensor:
    """Zero long-period pairs without changing the frequency/rotate-half layout.

    The HoPE cutoff uses the configured training context, never
    the query length or the number of retrieved tokens. Input dtype is preserved.
    """
    threshold = 2.0 * math.pi * period_multiplier / context_length
    pair_ids = torch.arange(inv_freq.numel(), device=inv_freq.device)
    keep = (inv_freq >= threshold) | (pair_ids == 0)
    return torch.where(keep, inv_freq, torch.zeros_like(inv_freq))


class Olmo3MSAPerLayerRotaryEmbedding(nn.Module):
    """Build and dispatch independent RoPE tables for each attention type."""

    def __init__(self, config: Olmo3MSALogGateConfig, device=None):
        super().__init__()
        self.config = config
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.layer_types = sorted(set(config.layer_types))
        self.rope_type: dict[str, str] = {}

        for layer_type in self.layer_types:
            rope_params = config.rope_parameters[layer_type]
            rope_type = rope_params["rope_type"]
            self.rope_type[layer_type] = rope_type
            inv_freq, attention_scaling = self._compute_parameters(
                layer_type, rope_type, device=device
            )
            self.register_buffer(
                f"{layer_type}_inv_freq", inv_freq, persistent=False
            )
            self.register_buffer(
                f"{layer_type}_original_inv_freq", inv_freq.clone(), persistent=False
            )
            setattr(
                self,
                f"{layer_type}_attention_scaling",
                attention_scaling,
            )

    def _apply(self, fn, recurse=True):
        """Move the module without ever retaining rounded low-precision tables."""
        super()._apply(fn, recurse=recurse)
        for layer_type in self.layer_types:
            name = f"{layer_type}_inv_freq"
            target = getattr(self, name)
            if target.device.type == "meta":
                continue
            inv_freq, attention_scaling = self._compute_parameters(
                layer_type, self.rope_type[layer_type], device=target.device
            )
            self._buffers[name] = inv_freq
            self._buffers[f"{layer_type}_original_inv_freq"] = inv_freq.clone()
            setattr(
                self,
                f"{layer_type}_attention_scaling",
                attention_scaling,
            )
        return self

    def _compute_parameters(self, layer_type, rope_type, device=None):
        if rope_type == "default":
            inv_freq, attention_scaling = self.compute_default_rope_parameters(
                self.config, device=device, layer_type=layer_type
            )
        else:
            inv_freq, attention_scaling = ROPE_INIT_FUNCTIONS[rope_type](
                self.config, device=device, layer_type=layer_type
            )
        if self.config.msa_rope_mode == "hope" and layer_type == "full_attention":
            inv_freq = self._mask_hope_long_periods(inv_freq)
        return inv_freq, attention_scaling

    def _mask_hope_long_periods(self, inv_freq: torch.Tensor) -> torch.Tensor:
        """HoPE: zero pairs with periods beyond L / m."""
        return mask_hope_frequencies(
            inv_freq,
            context_length=self.config.msa_hope_context_length,
            period_multiplier=self.config.msa_hope_period_multiplier,
        )

    @staticmethod
    def compute_default_rope_parameters(
        config, device=None, seq_len=None, layer_type=None
    ):
        """Compute ordinary RoPE from the selected layer-type dictionary."""
        base = config.rope_parameters[layer_type]["rope_theta"]
        dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, dim, 2, dtype=torch.int64)
                .to(device=device, dtype=torch.float)
                / dim
            )
        )
        return inv_freq, 1.0

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids, layer_type=None):
        if layer_type not in self.rope_type:
            raise ValueError(
                f"Unknown RoPE layer_type {layer_type!r}; expected one of "
                f"{tuple(self.layer_types)}"
            )
        inv_freq = getattr(self, f"{layer_type}_inv_freq")
        attention_scaling = getattr(self, f"{layer_type}_attention_scaling")
        inv_freq_expanded = (
            inv_freq[None, :, None]
            .float()
            .expand(position_ids.shape[0], -1, 1)
            .to(x.device)
        )
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = (
            x.device.type
            if isinstance(x.device.type, str) and x.device.type != "mps"
            else "cpu"
        )
        with maybe_autocast(device_type=device_type, enabled=False):
            freqs = (
                inv_freq_expanded.float() @ position_ids_expanded.float()
            ).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * attention_scaling
            sin = emb.sin() * attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


__all__ = ["Olmo3MSAPerLayerRotaryEmbedding", "mask_hope_frequencies"]
