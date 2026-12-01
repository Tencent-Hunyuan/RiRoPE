"""Defaults for shareable HF model configurations."""


def prepare_inference_config(config):
    """Enable cached generation and remove local checkpoint/converter paths."""
    if isinstance(config, dict):
        config.pop("_provenance", None)
        config.pop("_name_or_path", None)
        config.pop("name_or_path", None)
        config["use_cache"] = True
    else:
        if hasattr(config, "_provenance"):
            delattr(config, "_provenance")
        config._name_or_path = ""
        config.use_cache = True
    return config
