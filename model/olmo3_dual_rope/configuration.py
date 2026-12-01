"""OlmoDualRope config — OLMo3 with per-layer-type RoPE.

Olmo3's long-context Stage-3 recipe applies YaRN **only to the full-attention
layers**; the 3/4 sliding-window layers keep the original (un-scaled) RoPE
(their 4096 window is well within the pre-extension 8192 context, so there is
nothing to extend). HF's stock ``Olmo3`` cannot express this — it builds a
single global ``Olmo3RotaryEmbedding`` shared by every layer, so any
``rope_scaling`` is applied to all layers.

This config subclasses ``Olmo3Config`` and stores ``rope_parameters`` as a dict
keyed by ``layer_type`` (``full_attention`` / ``sliding_attention``). The paired
``modeling.py`` builds one rotary embedding per layer_type (à la Gemma3) and
dispatches by ``attention_type``.

Config-side mechanics mirror ``Gemma3TextConfig``: we override
``convert_rope_params_to_dict`` so ``rope_theta`` is filled **inside each
per-layer dict** rather than as a top-level key. This matters because the base
``convert_rope_params_to_dict`` does ``rope_parameters.setdefault("rope_theta", ...)``
on the top-level dict, which would inject a non-layer-type key and force
``standardize_rope_params`` down its Case-1 (single global) branch instead of
the Case-2 (per-layer) branch.

Example ``rope_parameters`` (YaRN on full, plain RoPE on sliding)::

    "rope_parameters": {
        "full_attention": {
            "rope_type": "yarn", "rope_theta": 500000, "factor": 8.0,
            "original_max_position_embeddings": 8192,
            "attention_factor": 1.2079441541679836,
            "beta_fast": 32.0, "beta_slow": 1.0
        },
        "sliding_attention": {"rope_type": "default", "rope_theta": 500000}
    }

Weights are structurally identical to stock OLMo3 (RoPE is computed at runtime,
not stored), so an OLMo3 checkpoint (e.g. the 8k ``stage1-*`` revision) loads
directly under this config.
"""

from typing import Any, Dict, Optional

from transformers.models.olmo3.configuration_olmo3 import Olmo3Config


class OlmoDualRopeConfig(Olmo3Config):
    """OLMo3 with per-layer-type RoPE (YaRN on full-attention, plain on sliding)."""

    model_type = "olmo3_dual_rope"

    # Fallback rope_theta per attention family, used only when neither the
    # per-layer dict nor an explicit rope_theta supplies one. OLMo3 uses the same
    # base (500000) for both; keep them equal.
    default_theta = {"full_attention": 500000.0, "sliding_attention": 500000.0}

    def __init__(
        self,
        rope_parameters: Optional[Dict[str, Any]] = None,
        chunk_prefill_size: int = 4096,
        chunk_prefill_threshold: int = 0,
        **kwargs,
    ):
        # Olmo3Config.__init__ builds layer_types and stashes rope_parameters,
        # then PreTrainedConfig.__init__ calls our convert_rope_params_to_dict.
        super().__init__(rope_parameters=rope_parameters, **kwargs)
        # Inference-only dense chunked prefill. Disabled by default so existing
        # training and evaluation behavior is unchanged unless explicitly
        # enabled by the launcher/model args.
        self.chunk_prefill_size = int(chunk_prefill_size)
        self.chunk_prefill_threshold = int(chunk_prefill_threshold)
        if self.chunk_prefill_threshold < 0:
            raise ValueError(
                "chunk_prefill_threshold must be >= 0, got "
                f"{self.chunk_prefill_threshold}"
            )
        if self.chunk_prefill_threshold > 0 and self.chunk_prefill_size <= 0:
            raise ValueError(
                "chunk_prefill_size must be positive when chunked prefill is "
                f"enabled, got {self.chunk_prefill_size}"
            )

    def convert_rope_params_to_dict(self, ignore_keys_at_rope_validation=None, **kwargs):
        """Standardize per-layer-type rope (mirrors Gemma3TextConfig).

        Ensures ``rope_theta`` is set *inside* each layer_type sub-dict so
        ``standardize_rope_params`` takes its Case-2 (per-layer) branch. Falls
        back to stock (single global) behaviour if ``rope_parameters`` is not
        keyed by layer_type.
        """
        rope_scaling = kwargs.pop("rope_scaling", None)
        self.rope_parameters = rope_scaling or self.rope_parameters
        layer_types = set(getattr(self, "layer_types", []) or [])

        # Non-per-layer input (None or a flat rope dict) -> defer to base, which
        # handles the single global case (and legacy rope_scaling migration).
        if not (isinstance(self.rope_parameters, dict) and set(self.rope_parameters).issubset(layer_types) and layer_types):
            return super().convert_rope_params_to_dict(
                ignore_keys_at_rope_validation=ignore_keys_at_rope_validation, **kwargs
            )

        # Per-layer branch: fill rope_theta inside each layer_type dict.
        rope_theta = kwargs.pop("rope_theta", getattr(self, "rope_theta", None))
        for layer_type in layer_types:
            sub = self.rope_parameters.setdefault(layer_type, {"rope_type": "default"})
            sub.setdefault("rope_theta", rope_theta if rope_theta is not None else self.default_theta[layer_type])

        self.standardize_rope_params()

        # Validate each layer_type's rope sub-dict individually. We cannot call
        # the stock ``validate_rope`` here: for a scaled type (yarn/longrope) it
        # reads ``self.rope_parameters["original_max_position_embeddings"]`` from
        # the TOP level (a factor-vs-context sanity check), which does not exist
        # in the per-layer layout and would KeyError. Each sub-dict is itself a
        # valid single-rope dict, so dispatch to the per-type ``_validate_*``.
        for layer_type in layer_types:
            sub = self.rope_parameters[layer_type]
            rope_type = sub.get("rope_type", sub.get("type", "default"))
            sub["rope_type"] = rope_type
            validation_fn = getattr(self, f"_validate_{rope_type}_rope_parameters", None)
            if validation_fn is not None:
                # yarn's validation still reads the top-level original_max_position_embeddings;
                # temporarily expose the sub-dict as the active one so it resolves.
                saved = self.rope_parameters
                self.rope_parameters = sub
                try:
                    validation_fn(sub, ignore_keys=ignore_keys_at_rope_validation)
                finally:
                    self.rope_parameters = saved
        return kwargs


__all__ = ["OlmoDualRopeConfig"]
