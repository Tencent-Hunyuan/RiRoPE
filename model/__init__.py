"""Register the two paper model types with Hugging Face."""
from . import olmo3_dual_rope, olmo3_msa_loggate


def register_training_models():
    """Load VeOmni only for training, preserving the HF-only evaluation path."""
    from veomni.models.loader import MODEL_CONFIG_REGISTRY, MODELING_REGISTRY
    from .olmo3_dual_rope import OlmoDualRopeConfig, OlmoDualRopeForCausalLM
    from .olmo3_msa_loggate import Olmo3MSALogGateConfig, MSALogGateForCausalLM, MSALogGateModel

    MODEL_CONFIG_REGISTRY.register("olmo3_dual_rope")(lambda: OlmoDualRopeConfig)
    MODEL_CONFIG_REGISTRY.register("olmo3_msa_loggate")(lambda: Olmo3MSALogGateConfig)
    MODELING_REGISTRY.register("olmo3_dual_rope")(lambda architecture: OlmoDualRopeForCausalLM)
    MODELING_REGISTRY.register("olmo3_msa_loggate")(
        lambda architecture: MSALogGateForCausalLM if "ForCausalLM" in architecture else MSALogGateModel
    )
