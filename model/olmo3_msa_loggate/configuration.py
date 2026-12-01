"""Configuration for OLMo3 with end-to-end MSA LogGate attention."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

from transformers.models.olmo3.configuration_olmo3 import Olmo3Config


_VALID_MSA_ROPE_MODES = ("vanilla_rope", "yarn", "hope", "rirope", "nope")
_VALID_SCORE_TRANSFORMS = ("none", "logsoftmax", "logsoftmax-ps")


class Olmo3MSALogGateConfig(Olmo3Config):
    """Stock OLMo3 configuration plus the MSA LogGate experiment knobs."""

    model_type = "olmo3_msa_loggate"

    def __init__(
        self,
        *,
        vocab_size: int = 100278,
        hidden_size: int = 4096,
        intermediate_size: int = 11008,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: int | None = 32,
        hidden_act: str = "silu",
        max_position_embeddings: int = 131072,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        pad_token_id: int | None = 100277,
        bos_token_id: int | None = None,
        eos_token_id: int | None = 100257,
        rope_theta: float = 500000.0,
        rope_parameters: Optional[Dict[str, Any]] = None,
        rope_scaling=None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        sliding_window: int | None = 4096,
        full_attn_interleave: int = 4,
        replace_full_attention_with_msa: bool = True,
        layerwise_qk_norm: bool = True,
        msa_block_size: int = 128,
        msa_topk: int = 16,
        msa_force_local_blocks: int = 0,
        msa_score_transform: str = "logsoftmax-ps",
        msa_softmax1: bool = True,
        msa_rope_mode: str = "vanilla_rope",
        msa_index_rope: bool = True,
        msa_hope_context_length: int | None = None,
        msa_hope_period_multiplier: float = 2.0,
        index_head_dim: int | None = None,
        index_n_heads: int | None = None,
        chunk_prefill_size: int = 4096,
        chunk_prefill_threshold: int = 0,
        layer_types: list[str] | None = None,
        **kwargs,
    ):
        if layer_types is None:
            layer_types = [
                "full_attention"
                if full_attn_interleave > 0
                and (i + 1) % full_attn_interleave == 0
                else "sliding_attention"
                for i in range(num_hidden_layers)
            ]

        # Historical MSA configs serialize this derived field explicitly.
        serialized_head_dim = kwargs.pop("head_dim", None)
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            hidden_act=hidden_act,
            max_position_embeddings=max_position_embeddings,
            initializer_range=initializer_range,
            rms_norm_eps=rms_norm_eps,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            rope_theta=rope_theta,
            rope_parameters=rope_parameters,
            rope_scaling=rope_scaling,
            attention_bias=attention_bias,
            attention_dropout=attention_dropout,
            sliding_window=sliding_window,
            layer_types=layer_types,
            **kwargs,
        )

        derived_head_dim = self.hidden_size // self.num_attention_heads
        if serialized_head_dim is not None and int(serialized_head_dim) != derived_head_dim:
            raise ValueError(
                f"head_dim ({serialized_head_dim}) must equal hidden_size // "
                f"num_attention_heads ({derived_head_dim})"
            )
        self.head_dim = derived_head_dim

        self.full_attn_interleave = full_attn_interleave
        self.replace_full_attention_with_msa = replace_full_attention_with_msa
        self.layerwise_qk_norm = layerwise_qk_norm
        self.msa_block_size = msa_block_size
        self.msa_topk = msa_topk
        self.msa_force_local_blocks = msa_force_local_blocks
        self.msa_score_transform = msa_score_transform
        self.msa_softmax1 = msa_softmax1
        self.msa_rope_mode = msa_rope_mode
        self.msa_index_rope = msa_index_rope
        self.msa_hope_context_length = (
            int(msa_hope_context_length)
            if msa_hope_context_length is not None
            else None
        )
        self.msa_hope_period_multiplier = float(msa_hope_period_multiplier)
        self.index_head_dim = int(index_head_dim or self.head_dim)
        self.index_n_heads = int(index_n_heads or self.num_key_value_heads)
        self.chunk_prefill_size = chunk_prefill_size
        self.chunk_prefill_threshold = chunk_prefill_threshold

        if self.head_dim not in (64, 96, 128):
            raise ValueError(
                f"MSA CuTe attention requires head_dim in (64, 96, 128), got {self.head_dim}"
            )
        if self.msa_block_size != 128:
            raise ValueError(
                "MSA CuTe attention currently requires msa_block_size=128, got "
                f"{self.msa_block_size}"
            )
        if self.msa_topk < 1:
            raise ValueError(f"msa_topk must be positive, got {self.msa_topk}")
        if self.msa_force_local_blocks < 0:
            raise ValueError(
                "msa_force_local_blocks must be >= 0, got "
                f"{self.msa_force_local_blocks}"
            )
        if self.msa_score_transform not in _VALID_SCORE_TRANSFORMS:
            raise ValueError(
                "msa_score_transform must be one of "
                f"{_VALID_SCORE_TRANSFORMS}, got {self.msa_score_transform!r}"
            )
        if self.msa_rope_mode not in _VALID_MSA_ROPE_MODES:
            raise ValueError(
                f"msa_rope_mode must be one of {_VALID_MSA_ROPE_MODES}, "
                f"got {self.msa_rope_mode!r}"
            )
        if self.msa_rope_mode in ("rirope", "nope") and self.msa_index_rope:
            raise ValueError(
                f"msa_rope_mode={self.msa_rope_mode!r} requires "
                "msa_index_rope=False: the indexer must score content with NoPE"
            )
        if self.msa_rope_mode == "hope":
            if not self.msa_index_rope:
                raise ValueError(
                    "msa_rope_mode='hope' requires msa_index_rope=True: main and "
                    "indexer Q/K must use the same HoPE position embeddings"
                )
            if not self.uses_per_layer_rope:
                raise ValueError(
                    "msa_rope_mode='hope' requires rope_parameters keyed by "
                    "'full_attention' and 'sliding_attention' so HoPE cannot "
                    "leak into sliding layers"
                )
            full_rope_type = self.rope_parameters["full_attention"]["rope_type"]
            sliding_rope_type = self.rope_parameters["sliding_attention"]["rope_type"]
            if full_rope_type != "default" or sliding_rope_type != "default":
                raise ValueError(
                    "msa_rope_mode='hope' requires default base RoPE for both "
                    "full_attention and sliding_attention, got "
                    f"{full_rope_type!r} and {sliding_rope_type!r}"
                )
            if self.msa_hope_context_length is None:
                raise ValueError(
                    "msa_rope_mode='hope' requires msa_hope_context_length"
                )
            if self.msa_hope_context_length <= 0:
                raise ValueError(
                    "msa_hope_context_length must be positive, got "
                    f"{self.msa_hope_context_length}"
                )
            if self.msa_hope_period_multiplier <= 0:
                raise ValueError(
                    "msa_hope_period_multiplier must be positive, got "
                    f"{self.msa_hope_period_multiplier}"
                )
        if self.msa_rope_mode == "yarn":
            if not self.uses_per_layer_rope:
                raise ValueError(
                    "msa_rope_mode='yarn' requires rope_parameters keyed by "
                    "'full_attention' and 'sliding_attention'"
                )
            full_rope_type = self.rope_parameters["full_attention"]["rope_type"]
            sliding_rope_type = self.rope_parameters["sliding_attention"]["rope_type"]
            if full_rope_type != "yarn" or sliding_rope_type != "default":
                raise ValueError(
                    "msa_rope_mode='yarn' requires full_attention YaRN and "
                    "sliding_attention default RoPE, got "
                    f"{full_rope_type!r} and {sliding_rope_type!r}"
                )
        if self.attention_dropout != 0.0:
            raise ValueError("MSA LogGate does not implement attention dropout")
        if self.index_n_heads > self.num_key_value_heads or (
            self.num_key_value_heads % self.index_n_heads != 0
        ):
            raise ValueError(
                f"index_n_heads ({self.index_n_heads}) must divide num_key_value_heads "
                f"({self.num_key_value_heads})"
            )
        if self.index_head_dim not in (32, 64, 128, 256):
            raise ValueError(
                f"index_head_dim must be one of 32/64/128/256, got {self.index_head_dim}"
            )
        if self.msa_index_rope and self.index_head_dim != self.head_dim:
            raise ValueError(
                "index RoPE requires index_head_dim == head_dim, got "
                f"{self.index_head_dim} != {self.head_dim}"
            )
        if self.chunk_prefill_threshold > 0 and self.chunk_prefill_size <= 0:
            raise ValueError(
                "chunk_prefill_size must be positive when chunked prefill is "
                f"enabled, got {self.chunk_prefill_size}"
            )
        if self.chunk_prefill_threshold < 0:
            raise ValueError(
                "chunk_prefill_threshold must be >= 0, got "
                f"{self.chunk_prefill_threshold}"
            )

    @property
    def uses_per_layer_rope(self) -> bool:
        """Whether RoPE parameters are keyed by every configured layer type."""
        layer_types = set(getattr(self, "layer_types", []) or [])
        return bool(
            layer_types
            and isinstance(self.rope_parameters, dict)
            and set(self.rope_parameters) == layer_types
        )

    def convert_rope_params_to_dict(
        self, ignore_keys_at_rope_validation=None, **kwargs
    ):
        """Normalize both legacy flat RoPE and per-layer Stage-3 RoPE configs.

        This mirrors Transformers' per-layer RoPE handling while remaining local
        to the MSA package. Historical Stage-2 configs keep their single flat
        RoPE dictionary; Stage-3 configs can provide separate parameters for
        full/MSA and sliding-attention layers.
        """
        rope_scaling = kwargs.pop("rope_scaling", None)
        self.rope_parameters = rope_scaling or self.rope_parameters
        layer_types = set(getattr(self, "layer_types", []) or [])

        is_per_layer = bool(
            layer_types
            and isinstance(self.rope_parameters, dict)
            and self.rope_parameters
            and set(self.rope_parameters).issubset(layer_types)
        )
        if not is_per_layer:
            return super().convert_rope_params_to_dict(
                ignore_keys_at_rope_validation=ignore_keys_at_rope_validation,
                **kwargs,
            )

        rope_theta = kwargs.pop("rope_theta", getattr(self, "rope_theta", None))
        for layer_type in layer_types:
            sub = self.rope_parameters.setdefault(layer_type, {"rope_type": "default"})
            sub.setdefault(
                "rope_theta", rope_theta if rope_theta is not None else 500000.0
            )

        self.standardize_rope_params()
        for layer_type in layer_types:
            sub = self.rope_parameters[layer_type]
            rope_type = sub.get("rope_type", sub.get("type", "default"))
            sub["rope_type"] = rope_type
            validation_fn = getattr(self, f"_validate_{rope_type}_rope_parameters", None)
            if validation_fn is not None:
                saved = self.rope_parameters
                self.rope_parameters = sub
                try:
                    validation_fn(
                        sub, ignore_keys=ignore_keys_at_rope_validation
                    )
                finally:
                    self.rope_parameters = saved
        return kwargs


__all__ = ["Olmo3MSALogGateConfig"]
