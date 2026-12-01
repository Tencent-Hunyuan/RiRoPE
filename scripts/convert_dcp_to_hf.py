"""Convert a veomni DCP checkpoint to HF safetensors format.

The DCP checkpoint saved by veomni wraps the model state dict under a
``model.`` top-level key (e.g. ``model.lm_head.weight``).  This script:

1. Builds the target model from a config JSON (using AutoConfig + AutoModel)
   so that all tensor shapes/dtypes are known before loading.
2. Loads the DCP shards into a CPU state dict via
   ``torch.distributed.checkpoint.load`` (single-process, no dist init needed
   thanks to ``CpuDefaultLoadPlanner``).
3. Strips the ``model.`` prefix from every key to get HF-compatible names.
4. Casts to the config's ``torch_dtype`` (default bfloat16) and does a strict
   ``load_state_dict`` so any key mismatch is caught immediately.
5. Saves the result with ``model.save_pretrained()`` (safetensors + config).

Usage::

    python scripts/convert_dcp_to_hf.py \\
        --dcp_dir  exps/.../checkpoints/global_step_20000 \\
        --config   configs/stage2/rirope.json \\
        --out_dir  exps/.../checkpoints/global_step_20000/hf_ckpt \\
        [--tokenizer_dir /data/models/olmo3-stage1]

Arguments
---------
--dcp_dir       Directory that contains ``__*.distcp`` files and ``.metadata``.
--config        Path to the HF config JSON for the *target* model_type
                (e.g. ``configs/stage2/rirope.json``).
--out_dir       Output directory for the HF checkpoint.
--tokenizer_dir (optional) Copy tokenizer files from this directory into
                out_dir so the checkpoint is self-contained.
--dtype         Target dtype: bfloat16 (default) or float32.
"""
import argparse
import shutil
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Make sure model registrations happen before any HF AutoClass usage.
import model  # noqa: F401

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from scripts.export_utils import prepare_inference_config


# ---------------------------------------------------------------------------
# Single-process DCP loader
# ---------------------------------------------------------------------------

class _CpuDefaultLoadPlanner(DefaultLoadPlanner):
    """DefaultLoadPlanner that always targets CPU storage."""

    def resolve_tensor(self, read_item):
        t = super().resolve_tensor(read_item)
        return t.cpu() if t.device.type != "cpu" else t


def load_dcp_to_state_dict(dcp_dir: str, state_dict: dict) -> dict:
    """Load a DCP checkpoint directory into *state_dict* in-place.

    Uses ``torch.distributed.checkpoint.load`` in a single-process context
    (no ``dist.init_process_group`` required).  All tensors land on CPU.

    Parameters
    ----------
    dcp_dir:
        Directory containing ``.distcp`` shards and ``.metadata``.
    state_dict:
        A dict whose keys and tensor shapes match the DCP metadata.
        Tensors should be pre-allocated on CPU (float32 is fine; we cast
        to the target dtype after loading).

    Returns
    -------
    The same ``state_dict`` dict, populated with loaded values.
    """
    dcp.load(
        state_dict=state_dict,
        storage_reader=dcp.FileSystemReader(dcp_dir),
        planner=_CpuDefaultLoadPlanner(),
        no_dist=True,
    )
    return state_dict


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------

def convert(args):
    if os.path.exists(args.out_dir):
        raise FileExistsError(f"Output directory already exists; choose a new directory: {args.out_dir}")
    print(f"[convert_dcp_to_hf] DCP dir : {args.dcp_dir}")
    print(f"[convert_dcp_to_hf] Config  : {args.config}")
    print(f"[convert_dcp_to_hf] Out dir : {args.out_dir}")

    # 1. Build model on CPU (meta device is also fine but CPU is simpler here)
    cfg = AutoConfig.from_pretrained(args.config)
    prepare_inference_config(cfg)
    print(f"[convert_dcp_to_hf] model_type = {cfg.model_type}")

    print("[convert_dcp_to_hf] Building model skeleton on CPU …")
    target_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    model = AutoModelForCausalLM.from_config(cfg, dtype=target_dtype, attn_implementation="eager")
    model.eval()

    # 2. Prepare state dict with DCP key prefix ("model.<hf_key>")
    hf_sd = model.state_dict()  # HF parameter names and CPU tensors in target_dtype
    dcp_sd = {f"model.{k}": v for k, v in hf_sd.items()}

    # 3. Load DCP shards into dcp_sd
    print(f"[convert_dcp_to_hf] Loading DCP shards from {args.dcp_dir} …")
    load_dcp_to_state_dict(args.dcp_dir, dcp_sd)

    # 4. Strip "model." prefix → HF names
    loaded_sd = {k[len("model."):]: v for k, v in dcp_sd.items()}

    # 5. Cast to target dtype
    print(f"[convert_dcp_to_hf] Casting to {target_dtype} …")
    loaded_sd = {k: v.to(target_dtype) for k, v in loaded_sd.items()}

    # 6. Strict load — catches any key/shape mismatch immediately
    incompatible = model.load_state_dict(loaded_sd, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"State dict mismatch!\n"
            f"  missing : {incompatible.missing_keys}\n"
            f"  unexpected: {incompatible.unexpected_keys}"
        )
    print(f"[convert_dcp_to_hf] Loaded {len(loaded_sd)} tensors — strict match OK.")

    # 7. Save HF checkpoint
    os.makedirs(args.out_dir, exist_ok=False)
    print(f"[convert_dcp_to_hf] Saving to {args.out_dir} …")
    model.save_pretrained(args.out_dir, safe_serialization=True)
    print(f"[convert_dcp_to_hf] Saved model.safetensors + config.json")

    # 8. Copy tokenizer if requested
    if args.tokenizer_dir:
        print(f"[convert_dcp_to_hf] Copying tokenizer from {args.tokenizer_dir} …")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
        tokenizer.save_pretrained(args.out_dir)
        print("[convert_dcp_to_hf] Tokenizer copied.")

    print("[convert_dcp_to_hf] Done.")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dcp_dir",  required=True,  help="DCP checkpoint directory (contains .distcp + .metadata)")
    p.add_argument("--config",   required=True,  help="HF config JSON path for the target model_type")
    p.add_argument("--out_dir",  required=True,  help="Output directory for HF safetensors checkpoint")
    p.add_argument("--tokenizer_dir", default=None, help="Tokenizer directory to copy into out_dir")
    p.add_argument("--dtype",    default="bfloat16", choices=["bfloat16", "float32"])
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    convert(args)
