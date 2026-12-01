"""Build a portable torchrun command from a paper recipe."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("full", "rope", "hope", "nope", "rirope", "index_nope")


def build_command(args, extra):
    stage = args.stage
    config = (args.config or ROOT / "configs" / f"stage{stage}" / f"{args.variant}.json").resolve()
    cfg = json.loads(config.read_text())
    for path, label in [(args.model, "checkpoint"), (args.data, "training data"), (args.tokenizer or args.model, "tokenizer")]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")
    checkpoint_config = json.loads((args.model / "config.json").read_text())
    expected = cfg["model_type"]
    if checkpoint_config.get("model_type") != expected and not (
        stage == 2 and args.variant == "full" and checkpoint_config.get("model_type") == "olmo3"
    ):
        raise ValueError(f"Expected {expected} checkpoint. Run convert_checkpoint.py before sparse Stage 2.")
    if stage == 3 and args.config is None and args.variant != "full":
        source_mode = {"rirope":"rirope", "nope":"nope", "hope":"hope",
                       "rope":"vanilla_rope", "index_nope":"vanilla_rope"}[args.variant]
        source_index = args.variant in ("rope", "hope")
        if checkpoint_config.get("msa_rope_mode", "vanilla_rope") != source_mode or checkpoint_config.get("msa_index_rope", True) != source_index:
            raise ValueError("Stage 3 must start from the matching Stage-2 positional variant")
    if stage == 3 and args.output.resolve() in [args.model.resolve(), *args.model.resolve().parents]:
        raise ValueError("Stage 3 needs a new output directory outside the Stage-2 checkpoint run")
    size = args.context_length or (8192 if stage == 2 else 65536)
    horizon = args.train_tokens or (50331648000 if stage == 2 else 50000297984)
    command = [sys.executable, "-m", "torch.distributed.run", f"--nnodes={args.nodes}",
               f"--nproc-per-node={args.gpus}", f"--node-rank={args.node_rank}"]
    if args.nodes == 1:
        command += ["--standalone"]
    else:
        command += [f"--master-addr={args.master_addr}", f"--master-port={args.master_port}"]
    command += ["-m", "train.pretrain", str(ROOT / "configs" / f"stage{stage}.yaml")]
    settings = {
        "model.config_path": str(config), "model.model_path": str(args.model.resolve()),
        "model.tokenizer_path": str((args.tokenizer or args.model).resolve()),
        "data.train_path": str(args.data.resolve()), "data.max_seq_len": size,
        "data.train_size": horizon, "data.dataloader.num_workers": args.data_workers,
        "train.micro_batch_size": args.micro_batch or (4 if stage == 2 else 1),
        "train.global_batch_size": args.global_batch or (256 if stage == 2 else 64),
        "train.checkpoint.output_dir": str(args.output.resolve()),
        "train.checkpoint.load_path": args.resume,
    }
    for key, value in settings.items():
        command += ["--" + key, str(value)]
    return command + extra


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=int, choices=[2, 3], required=True)
    p.add_argument("--variant", choices=VARIANTS, default="rirope")
    p.add_argument("--model", type=Path, required=True, help="Stage-1 mean-init or the corresponding Stage-2 HF checkpoint")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--data", type=Path, required=True, help="Existing plaintext Parquet directory, with a text column")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, help="Override architecture, e.g. configs/tiny.json for a smoke")
    p.add_argument("--gpus", type=int, default=int(os.environ.get("NPROC_PER_NODE", "1")))
    p.add_argument("--nodes", type=int, default=int(os.environ.get("NNODES", "1")))
    p.add_argument("--node-rank", type=int, default=int(os.environ.get("NODE_RANK", "0")))
    p.add_argument("--master-addr", default=os.environ.get("MASTER_ADDR", "127.0.0.1"))
    p.add_argument("--master-port", type=int, default=int(os.environ.get("MASTER_PORT", "29500")))
    p.add_argument("--micro-batch", type=int)
    p.add_argument("--global-batch", type=int)
    p.add_argument("--context-length", type=int)
    p.add_argument("--train-tokens", type=int)
    p.add_argument("--warmup-steps", type=int, default=200, help="Exact integer LR warmup steps for both stages")
    p.add_argument("--data-workers", type=int, default=16)
    p.add_argument("--resume", default="auto", help="Resume only this stage's DCP state; use a new output directory for Stage 3")
    p.add_argument("--stop-after", type=int, default=0, help="Smoke stop without changing the LR horizon")
    p.add_argument("--dry-run", action="store_true")
    args, extra = p.parse_known_args()
    if min(args.gpus, args.nodes) < 1 or args.stop_after < 0 or args.warmup_steps < 0:
        p.error("GPU/node counts must be positive and stop-after / warmup-steps nonnegative")
    command = build_command(args, extra)
    print(json.dumps(command, indent=2), flush=True)
    if args.dry_run:
        return
    env = os.environ.copy()
    env["LR_WARMUP_STEPS"] = str(args.warmup_steps)
    env["SMOKE_STOP_AFTER_STEPS"] = str(args.stop_after)
    env["Z_LOSS_MULTIPLIER"] = "1e-5"
    env["SKIP_STEP_ENABLE"] = "1"
    env["SKIP_STEP_SIGMA"] = "6"
    env["SKIP_STEP_WINDOW"] = "128"
    env.setdefault("WANDB_MODE", "offline")
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
