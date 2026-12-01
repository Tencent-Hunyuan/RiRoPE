"""Hugging Face registration; training adds the VeOmni registry explicitly."""

from transformers import AutoConfig, AutoModelForCausalLM

from .configuration import OlmoDualRopeConfig
from .modeling import OlmoDualRopeForCausalLM

OlmoDualRopeForCausalLM.config_class = OlmoDualRopeConfig

# ---- HF Auto registration (idempotent) ----
try:
    AutoConfig.register("olmo3_dual_rope", OlmoDualRopeConfig)
except ValueError:
    pass
try:
    AutoModelForCausalLM.register(OlmoDualRopeConfig, OlmoDualRopeForCausalLM)
except ValueError:
    pass






__all__ = [
    "OlmoDualRopeConfig",
    "OlmoDualRopeForCausalLM",
]
