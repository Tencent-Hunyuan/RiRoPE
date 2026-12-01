#!/usr/bin/env python3
"""Explicit GPU-only contiguous layer maps for OLMo3 long-context inference.

Device indices are local to each OLMES worker's CUDA_VISIBLE_DEVICES.
No torch import is needed to build/validate the map before workers are spawned.
"""

import argparse
import json
from collections import Counter
from pathlib import Path


def build_device_map(config: dict, gpus_per_model: int) -> dict[str, int]:
    if config.get("model_type") not in {"olmo3_msa_loggate", "olmo3_dual_rope"}:
        raise ValueError("explicit layer mapping supports olmo3_msa_loggate/olmo3_dual_rope only")
    if gpus_per_model not in {1, 2, 4, 8}:
        raise ValueError("gpus_per_model must be 1, 2, 4 or 8")
    if config.get("tie_word_embeddings", False):
        raise ValueError("this map requires untied input/output embeddings")
    n = config["num_hidden_layers"]
    types = config.get("layer_types", [])
    if n % gpus_per_model or len(types) != n:
        raise ValueError("complete decoder layers must divide evenly across GPUs")
    width = n // gpus_per_model
    partitions = [Counter(types[i * width:(i + 1) * width]) for i in range(gpus_per_model)]
    if any(part != partitions[0] for part in partitions):
        raise ValueError("uneven full/sliding layer counts would unbalance long-context KV cache")
    return {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        **{f"model.layers.{i}": i // width for i in range(n)},
        "model.norm": gpus_per_model - 1,
        "lm_head": gpus_per_model - 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--gpus-per-model", type=int, required=True)
    args = parser.parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    print(json.dumps(build_device_map(config, args.gpus_per_model)))


if __name__ == "__main__":
    main()
