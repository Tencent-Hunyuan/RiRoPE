"""Convert a dense OLMo3 checkpoint to OLMo3 MSA LogGate with mean-init indexers.

The MSA model keeps every dense OLMo3 parameter by name.  Its only new parameters
are the indexer projections and their per-head RMSNorm scales.  For the production
7B g8 configuration this converter initializes them as follows, independently in
each MSA layer::

    attention q_proj [32, 128, 4096]
      -> contiguous groups of 8 heads averaged
      -> indexer q_proj [4, 128, 4096]

    attention k_proj [32, 128, 4096]
      -> all 32 heads averaged
      -> indexer k_proj [1, 128, 4096]

    indexer q_norm / k_norm -> all ones

The means are accumulated in float32 and cast to the target checkpoint dtype.  No
``sqrt(group_size)`` rescaling is applied: the indexer performs an independent
128-dimensional RMSNorm immediately after each projection.

The script deliberately targets ``olmo3_msa_loggate`` only.  It verifies every
derived tensor against the formula above, rejects every unexplained target key,
and strict-loads the completed state dict before saving it.

Example (run from the repository root)::

    python scripts/convert_checkpoint.py \
      --base_path /path/to/Olmo-3-1025-7B-stage1-step1413814 \
      --target_config configs/stage2/rirope.json \
      --output_dir /path/to/olmo3_msa_loggate_g8_7b_stage1_mean_init

Use ``--dry_run`` first to perform all conversion and validation work without
writing the approximately 14 GiB checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Make ``python scripts/convert_checkpoint.py`` work without requiring
# callers to export PYTHONPATH first.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import model  # noqa: F401 -- register local model types with Hugging Face
import torch

from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig
from scripts.export_utils import prepare_inference_config


INDEXER_KEY_RE = re.compile(
    r"^(?P<attn_prefix>.+\.self_attn)\.indexer\."
    r"(?P<parameter>q_proj|k_proj|q_norm|k_norm)\.weight$"
)


def load_state_dict_from_path(path: str) -> Dict[str, torch.Tensor]:
    """Load a state dict from a safetensors directory or one checkpoint file."""
    if os.path.isfile(path):
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file

            return load_file(path)
        return torch.load(path, map_location="cpu", weights_only=True)

    if not os.path.isdir(path):
        raise FileNotFoundError(f"--base_path not found: {path}")

    index_json = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(index_json):
        from safetensors.torch import load_file

        with open(index_json, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        state_dict: Dict[str, torch.Tensor] = {}
        for shard in sorted(set(weight_map.values())):
            state_dict.update(load_file(os.path.join(path, shard)))
        return state_dict

    single_safetensors = os.path.join(path, "model.safetensors")
    if os.path.exists(single_safetensors):
        from safetensors.torch import load_file

        return load_file(single_safetensors)

    for name in ("pytorch_model.bin", "model.bin"):
        candidate = os.path.join(path, name)
        if os.path.exists(candidate):
            return torch.load(candidate, map_location="cpu", weights_only=True)

    raise FileNotFoundError(f"No safetensors/bin checkpoint found under {path}")


def load_config_dict(path: str) -> dict:
    config_path = os.path.join(path, "config.json") if os.path.isdir(path) else path
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_src_key(src_sd: Dict[str, torch.Tensor], dst_key: str) -> str:
    """Match a destination key while tolerating common ``model.`` prefix shifts."""
    if dst_key in src_sd:
        return dst_key
    if dst_key.startswith("model."):
        tail = dst_key[len("model.") :]
        for candidate in (tail, "model.model." + tail):
            if candidate in src_sd:
                return candidate
    candidate = "model." + dst_key
    if candidate in src_sd:
        return candidate
    return ""


def grouped_q_mean(
    source: torch.Tensor,
    *,
    num_attention_heads: int,
    num_index_heads: int,
    head_dim: int,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """Average contiguous attention-Q head groups into compact index-Q heads."""
    if source.ndim != 2:
        raise ValueError(f"q_proj must be rank 2, got shape {tuple(source.shape)}")
    if num_attention_heads % num_index_heads != 0:
        raise ValueError(
            f"num_index_heads ({num_index_heads}) must divide num_attention_heads "
            f"({num_attention_heads})"
        )
    expected_rows = num_attention_heads * head_dim
    if source.shape[0] != expected_rows:
        raise ValueError(
            f"q_proj has {source.shape[0]} rows, expected "
            f"num_attention_heads * head_dim = {expected_rows}"
        )
    group_size = num_attention_heads // num_index_heads
    grouped = source.detach().to(torch.float32).reshape(
        num_index_heads, group_size, head_dim, source.shape[1]
    )
    return grouped.mean(dim=1).reshape(num_index_heads * head_dim, source.shape[1]).to(
        target_dtype
    )


def shared_k_mean(
    source: torch.Tensor,
    *,
    num_key_value_heads: int,
    head_dim: int,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """Average all attention-K heads into the indexer's one shared key head."""
    if source.ndim != 2:
        raise ValueError(f"k_proj must be rank 2, got shape {tuple(source.shape)}")
    expected_rows = num_key_value_heads * head_dim
    if source.shape[0] != expected_rows:
        raise ValueError(
            f"k_proj has {source.shape[0]} rows, expected "
            f"num_key_value_heads * head_dim = {expected_rows}"
        )
    heads = source.detach().to(torch.float32).reshape(
        num_key_value_heads, head_dim, source.shape[1]
    )
    return heads.mean(dim=0).to(target_dtype)


def validate_target_config(config: dict) -> dict:
    """Resolve and validate the geometry assumed by the mean initialization."""
    if config.get("model_type") != "olmo3_msa_loggate":
        raise ValueError(
            "--target_config must have model_type='olmo3_msa_loggate', got "
            f"{config.get('model_type')!r}"
        )
    hidden_size = int(config["hidden_size"])
    num_attention_heads = int(config["num_attention_heads"])
    num_key_value_heads = int(config["num_key_value_heads"])
    head_dim = int(config.get("head_dim") or hidden_size // num_attention_heads)
    num_index_heads = int(config.get("index_n_heads") or num_key_value_heads)
    index_head_dim = int(config.get("index_head_dim") or head_dim)

    if hidden_size != num_attention_heads * head_dim:
        raise ValueError(
            f"hidden_size ({hidden_size}) must equal num_attention_heads * head_dim "
            f"({num_attention_heads} * {head_dim})"
        )
    if num_attention_heads != num_key_value_heads:
        raise ValueError(
            "mean-init currently requires OLMo3 MHA "
            f"(num_attention_heads == num_key_value_heads), got "
            f"{num_attention_heads} != {num_key_value_heads}"
        )
    if num_key_value_heads % num_index_heads != 0:
        raise ValueError(
            f"index_n_heads ({num_index_heads}) must divide num_key_value_heads "
            f"({num_key_value_heads})"
        )
    if index_head_dim != head_dim:
        raise ValueError(
            "mean-init requires index_head_dim == attention head_dim, got "
            f"{index_head_dim} != {head_dim}"
        )
    if not config.get("replace_full_attention_with_msa", True):
        raise ValueError("target config disables replace_full_attention_with_msa")

    return {
        "hidden_size": hidden_size,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "num_index_heads": num_index_heads,
        "index_head_dim": index_head_dim,
        "index_group_size": num_key_value_heads // num_index_heads,
    }


def derive_indexer_tensor(
    dst_key: str,
    dst_tensor: torch.Tensor,
    src_sd: Dict[str, torch.Tensor],
    geometry: dict,
) -> Tuple[torch.Tensor, dict, str]:
    """Create one indexer tensor and return it with report metadata/source key."""
    match = INDEXER_KEY_RE.match(dst_key)
    if match is None:
        raise KeyError(f"Not an indexer parameter: {dst_key}")
    parameter = match.group("parameter")
    attn_prefix = match.group("attn_prefix")

    if parameter in {"q_norm", "k_norm"}:
        derived = torch.ones_like(dst_tensor)
        return derived, {
            "dst_key": dst_key,
            "method": "rmsnorm_identity_ones",
            "target_shape": list(dst_tensor.shape),
        }, ""

    source_parameter = "q_proj" if parameter == "q_proj" else "k_proj"
    requested_src_key = f"{attn_prefix}.{source_parameter}.weight"
    src_key = find_src_key(src_sd, requested_src_key)
    if not src_key:
        raise KeyError(
            f"Cannot derive {dst_key}: source attention weight "
            f"{requested_src_key!r} was not found"
        )
    source = src_sd[src_key]

    if parameter == "q_proj":
        derived = grouped_q_mean(
            source,
            num_attention_heads=geometry["num_attention_heads"],
            num_index_heads=geometry["num_index_heads"],
            head_dim=geometry["head_dim"],
            target_dtype=dst_tensor.dtype,
        )
        method = "contiguous_attention_q_head_group_mean_fp32"
        detail = {"group_size": geometry["index_group_size"]}
    else:
        derived = shared_k_mean(
            source,
            num_key_value_heads=geometry["num_key_value_heads"],
            head_dim=geometry["head_dim"],
            target_dtype=dst_tensor.dtype,
        )
        method = "all_attention_k_heads_mean_fp32"
        detail = {"head_count": geometry["num_key_value_heads"]}

    if derived.shape != dst_tensor.shape:
        raise ValueError(
            f"Derived {dst_key} has shape {tuple(derived.shape)}, target expects "
            f"{tuple(dst_tensor.shape)}"
        )
    return derived, {
        "dst_key": dst_key,
        "src_key": src_key,
        "method": method,
        "source_shape": list(source.shape),
        "target_shape": list(dst_tensor.shape),
        **detail,
    }, src_key


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Convert dense OLMo3 -> olmo3_msa_loggate with grouped mean-init indexer"
    )
    parser.add_argument("--base_path", required=True, help="Dense OLMo3 checkpoint")
    parser.add_argument(
        "--target_config", required=True, help="olmo3_msa_loggate config JSON"
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="New directory for pytorch_model.bin, config.json, and report",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Convert and validate in memory without writing output files",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_weight = output_dir / "pytorch_model.bin"
    output_config = output_dir / "config.json"
    output_report = output_dir / "convert_report.json"
    if not args.dry_run and any(
        path.exists() for path in (output_weight, output_config, output_report, output_dir / "generation_config.json")
    ):
        raise FileExistsError(
            f"Refusing to overwrite an existing conversion under {output_dir}"
        )

    with open(args.target_config, "r", encoding="utf-8") as f:
        target_config = json.load(f)
    geometry = validate_target_config(target_config)
    source_config = load_config_dict(args.base_path)
    if source_config.get("model_type") not in {None, "olmo3"}:
        raise ValueError(
            "--base_path must be a dense OLMo3 checkpoint, got model_type="
            f"{source_config.get('model_type')!r}"
        )

    print(f"[load] source checkpoint: {os.path.abspath(args.base_path)}")
    src_sd = load_state_dict_from_path(args.base_path)
    print(f"[load] source tensors: {len(src_sd)}")

    # Conversion only allocates modules and copies weights, so eager operators avoid
    # requiring the GPU MSA kernels on a CPU conversion host.
    model_obj = AutoModelForCausalLM.from_config(
        AutoConfig.from_pretrained(args.target_config), attn_implementation="eager", dtype=torch.bfloat16
    )
    dst_sd = model_obj.state_dict()
    reference = {key: (tuple(value.shape), value.dtype) for key, value in dst_sd.items()}

    copied_exact: List[dict] = []
    derived_indexer: List[dict] = []
    missing: List[str] = []
    used_src_keys = set()

    for dst_key, dst_tensor in dst_sd.items():
        if INDEXER_KEY_RE.match(dst_key):
            derived, metadata, src_key = derive_indexer_tensor(
                dst_key, dst_tensor, src_sd, geometry
            )
            dst_sd[dst_key] = derived
            derived_indexer.append(metadata)
            if src_key:
                used_src_keys.add(src_key)
            continue

        src_key = find_src_key(src_sd, dst_key)
        if not src_key:
            missing.append(dst_key)
            continue
        src_tensor = src_sd[src_key]
        if src_tensor.shape != dst_tensor.shape:
            raise ValueError(
                f"Shape mismatch copying {src_key!r} {tuple(src_tensor.shape)} -> "
                f"{dst_key!r} {tuple(dst_tensor.shape)}; slicing is never allowed"
            )
        dst_sd[dst_key] = src_tensor.detach().clone().to(dst_tensor.dtype)
        copied_exact.append({"dst_key": dst_key, "src_key": src_key})
        used_src_keys.add(src_key)

    if missing:
        raise ValueError(
            "Target parameters have no source and no derivation rule:\n  "
            + "\n  ".join(sorted(missing))
        )
    if not derived_indexer:
        raise ValueError("Target model contains no MSA indexer parameters")

    expected_msa_layers = sum(
        1
        for layer_type in target_config.get("layer_types", [])
        if layer_type == "full_attention"
    )
    derived_layer_count = sum(
        item["method"] == "contiguous_attention_q_head_group_mean_fp32"
        for item in derived_indexer
    )
    if expected_msa_layers and derived_layer_count != expected_msa_layers:
        raise ValueError(
            f"Derived indexers for {derived_layer_count} layers, but target layer_types "
            f"contains {expected_msa_layers} full-attention/MSA layers"
        )

    # Formula verification is deliberately independent of the tensors assigned above.
    for item in derived_indexer:
        dst_key = item["dst_key"]
        if item["method"] == "rmsnorm_identity_ones":
            expected = torch.ones_like(dst_sd[dst_key])
        elif item["method"] == "contiguous_attention_q_head_group_mean_fp32":
            expected = grouped_q_mean(
                src_sd[item["src_key"]],
                num_attention_heads=geometry["num_attention_heads"],
                num_index_heads=geometry["num_index_heads"],
                head_dim=geometry["head_dim"],
                target_dtype=dst_sd[dst_key].dtype,
            )
        elif item["method"] == "all_attention_k_heads_mean_fp32":
            expected = shared_k_mean(
                src_sd[item["src_key"]],
                num_key_value_heads=geometry["num_key_value_heads"],
                head_dim=geometry["head_dim"],
                target_dtype=dst_sd[dst_key].dtype,
            )
        else:
            raise AssertionError(f"Unknown derivation method: {item['method']}")
        if not torch.equal(dst_sd[dst_key], expected):
            raise ValueError(f"Formula verification failed for {dst_key}")

    if set(dst_sd) != set(reference):
        raise ValueError("Target state-dict key set changed during conversion")
    for key, (shape, dtype) in reference.items():
        value = dst_sd[key]
        if tuple(value.shape) != shape or value.dtype != dtype:
            raise ValueError(
                f"{key!r} changed shape/dtype: expected {shape}/{dtype}, got "
                f"{tuple(value.shape)}/{value.dtype}"
            )

    load_result = model_obj.load_state_dict(dst_sd, strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise ValueError(
            f"strict load failed: missing={load_result.missing_keys}, "
            f"unexpected={load_result.unexpected_keys}"
        )

    extra_in_src = sorted(key for key in src_sd if key not in used_src_keys)
    report = {
        "converter": "scripts/convert_checkpoint.py",
        "target_config_sha256": sha256_file(Path(args.target_config)),
        "geometry": geometry,
        "copied_exact": copied_exact,
        "derived_indexer": derived_indexer,
        "random_init": [],
        "extra_in_src": extra_in_src,
        "strict_load": "passed",
        "formula_verification": "passed",
        "summary": {
            "total_dst": len(dst_sd),
            "total_src": len(src_sd),
            "copied_exact": len(copied_exact),
            "derived_indexer": len(derived_indexer),
            "derived_q_proj": sum(
                item["method"] == "contiguous_attention_q_head_group_mean_fp32"
                for item in derived_indexer
            ),
            "derived_k_proj": sum(
                item["method"] == "all_attention_k_heads_mean_fp32"
                for item in derived_indexer
            ),
            "identity_norm": sum(
                item["method"] == "rmsnorm_identity_ones"
                for item in derived_indexer
            ),
            "random_init": 0,
            "extra_in_src": len(extra_in_src),
        },
    }

    print("[summary]", report["summary"])
    print(
        "[indexer] q: contiguous groups of "
        f"{geometry['index_group_size']} attention heads; "
        f"k: mean of {geometry['num_key_value_heads']} KV heads; norms: ones"
    )
    print("[validate] derivation formulas passed; strict state-dict load passed")
    if extra_in_src:
        print(f"[extra_in_src] {len(extra_in_src)} unused source tensors")

    if args.dry_run:
        print("[dry_run] output files were not written")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_weight = output_dir / f".{output_weight.name}.tmp.{os.getpid()}"
    try:
        torch.save(dst_sd, temporary_weight)
        os.replace(temporary_weight, output_weight)
    finally:
        if temporary_weight.exists():
            temporary_weight.unlink()

    config_for_output = prepare_inference_config(dict(target_config))
    config_for_output["_provenance"] = {
        "converted_by": "scripts/convert_checkpoint.py",
        "indexer_q_init": (
            f"contiguous mean of {geometry['index_group_size']} attention q heads, "
            "accumulated in float32"
        ),
        "indexer_k_init": (
            f"mean of all {geometry['num_key_value_heads']} attention k heads, "
            "accumulated in float32"
        ),
        "indexer_norm_init": "ones (identity RMSNorm scale)",
        "random_init_parameters": 0,
    }
    with output_config.open("w", encoding="utf-8") as f:
        json.dump(config_for_output, f, indent=2, ensure_ascii=False)
        f.write("\n")

    GenerationConfig.from_model_config(AutoConfig.for_model(
        **{k: v for k, v in config_for_output.items() if k != "_provenance"}
    )).save_pretrained(output_dir)

    report["artifacts"] = {
        "pytorch_model.bin": {
            "bytes": output_weight.stat().st_size,
            "sha256": sha256_file(output_weight),
        },
        "config.json": {"sha256": sha256_file(output_config)},
    }
    with output_report.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")

    # Keep the directory self-contained enough for manual transfer; tokenizer files
    # remain intentionally external, matching the existing training launchers.
    source_readme = Path(args.base_path) / "README.md"
    if source_readme.exists():
        shutil.copyfile(source_readme, output_dir / "BASE_MODEL_README.md")

    print(f"[saved] {output_weight}")
    print(f"[saved] {output_config}")
    print(f"[saved] {output_report}")
    print(f"[sha256] {report['artifacts']['pytorch_model.bin']['sha256']}")


if __name__ == "__main__":
    main()
