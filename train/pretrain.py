"""Plaintext CPT with the paper's VeOmni 0.1.11 recipe."""
import os
from copy import deepcopy
from datetime import timedelta

import torch.distributed as dist
import torch.multiprocessing as mp

import model


def main():
    # These must be set before importing the production patches.
    os.environ.setdefault("LR_WARMUP_STEPS", "200")
    os.environ.setdefault("Z_LOSS_MULTIPLIER", "1e-5")
    os.environ.setdefault("SKIP_STEP_ENABLE", "1")
    os.environ.setdefault("SKIP_STEP_SIGMA", "6")
    os.environ.setdefault("SKIP_STEP_WINDOW", "128")
    model.register_training_models()
    from train import olmo3_patches  # noqa: F401
    from veomni.arguments import VeOmniArguments, parse_args
    from veomni.trainer.text_trainer import TextTrainer

    mp.set_sharing_strategy("file_system")
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=120))
    args = parse_args(VeOmniArguments)
    if args.train.accelerator.ulysses_size != 1:
        raise ValueError("The paper recipe does not support sequence parallelism")
    from train.checkpoint_compat import install, install_skipstep_state
    install()
    install_skipstep_state()
    if not isinstance(args.train.optimizer.no_decay_params, list):
        raise TypeError("no_decay_params must be a list, e.g. [embed]")
    trainer = TextTrainer(args)
    # HF exports are inference artifacts. Use a sanitized copy so training and
    # resume keep their original model configuration and explicit cache policy.
    from transformers import GenerationConfig, PretrainedConfig
    from scripts.export_utils import prepare_inference_config
    trainer.base.model_assets = [
        prepare_inference_config(deepcopy(asset)) if isinstance(asset, PretrainedConfig) else asset
        for asset in trainer.base.model_assets
    ]
    exported_config = next(asset for asset in trainer.base.model_assets if isinstance(asset, PretrainedConfig))
    trainer.base.model_assets.append(GenerationConfig.from_model_config(exported_config))
    trainer.train()


if __name__ == "__main__":
    main()
