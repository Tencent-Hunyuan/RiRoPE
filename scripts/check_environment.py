"""Validate the single Pixi environment used for training and evaluation."""
import argparse
import os
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/olmes")]

EXPECTED = {
    "torch": "2.9.1+cu129",
    "transformers": "5.2.0",
    "datasets": "2.21.0",
    "numpy": "2.4.1",
    "veomni": "0.1.11",
    "flash-attn": "2.8.3.post1",
    "lm-eval": "0.4.3",
    "triton": "3.5.1",
    "nvidia-cutlass-dsl": "4.6.2",
    "quack-kernels": "0.6.4",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-gpu-check", action="store_true", help="Check installation on a login/build node without testing GPU availability")
    args = parser.parse_args()
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    failures = []
    print(f"Python: {sys.executable}")
    for name, expected in EXPECTED.items():
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = "MISSING"
        print(f"{name}: {actual}")
        if actual != expected:
            failures.append(f"{name}: expected {expected}, got {actual}")
    if failures:
        raise SystemExit("\n".join(failures))

    import torch
    for name in ("cutlass.cute", "quack", "focus.kernels.msa", "model", "oe_eval"):
        try:
            module = import_module(name)
            print(f"{name}: {module.__file__}")
            if name in ("focus.kernels.msa", "model", "oe_eval"):
                if not Path(module.__file__).resolve().is_relative_to(ROOT):
                    failures.append(f"{name} is being imported from outside this release")
        except Exception as error:
            failures.append(f"{name}: {type(error).__name__}: {error}")
    if args.skip_gpu_check:
        print("GPU availability/capability check skipped; run pixi run check on the compute node before training/evaluation")
    elif not torch.cuda.is_available():
        failures.append("CUDA is required")
    else:
        for index in range(torch.cuda.device_count()):
            capability = torch.cuda.get_device_capability(index)
            print(index, torch.cuda.get_device_name(index), capability)
            if capability[0] != 9:
                failures.append("Production kernels require SM90")

    try:
        import model
        model.register_training_models()
        from veomni.trainer.text_trainer import TextTrainer  # noqa: F401
        print("Training imports OK")
    except Exception as error:
        failures.append(f"Training: {type(error).__name__}: {error}")
    try:
        from oe_eval.configs.tasks import TASK_CONFIGS
        from oe_eval.tasks.oe_eval_tasks import TASK_REGISTRY
        missing = {config["task_name"] for config in TASK_CONFIGS.values()} - set(TASK_REGISTRY)
        if missing:
            failures.append(f"Missing paper tasks: {sorted(missing)}")
        print(f"Evaluation imports OK ({len(TASK_CONFIGS)} task configurations)")
    except Exception as error:
        failures.append(f"Evaluation: {type(error).__name__}: {error}")
    if failures:
        raise SystemExit("\n".join(failures))
    print("Shared training/evaluation environment OK")


if __name__ == "__main__":
    main()
