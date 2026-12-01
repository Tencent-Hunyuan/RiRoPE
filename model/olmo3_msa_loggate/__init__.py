"""Hugging Face registration; training adds the VeOmni registry explicitly."""

from transformers import AutoConfig, AutoModelForCausalLM

from .configuration import Olmo3MSALogGateConfig
from .modeling import MSALogGateForCausalLM, MSALogGateModel

MSALogGateForCausalLM.config_class = Olmo3MSALogGateConfig
Olmo3MSALogGateForCausalLM = MSALogGateForCausalLM
Olmo3MSALogGateModel = MSALogGateModel






try:
    AutoConfig.register("olmo3_msa_loggate", Olmo3MSALogGateConfig)
except ValueError:
    pass
try:
    AutoModelForCausalLM.register(Olmo3MSALogGateConfig, MSALogGateForCausalLM)
except ValueError:
    pass


__all__ = [
    "Olmo3MSALogGateConfig",
    "Olmo3MSALogGateForCausalLM",
    "Olmo3MSALogGateModel",
    "MSALogGateForCausalLM",
    "MSALogGateModel",
]
