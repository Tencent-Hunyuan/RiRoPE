"""Preserve AdamW hyperparameters across PyTorch 2.9.1 DCP restoration.

PyTorch's optimizer state splitting can attach an empty group's hyperparameters
to the wrong group. Validate the serialized grouping, restore the tensor state
with the existing loader, and retain each group's saved options explicitly.
"""
from copy import deepcopy


def install():
    from veomni.checkpoint.dcp_checkpointer import OptimizerState
    from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

    original = OptimizerState.load_state_dict
    if getattr(original, "_rirope_group_fix", False):
        return

    def load_state_dict(self, state):
        if self.should_extra_parallel_aware:
            return original(self, state)
        current = get_optimizer_state_dict(self.model, self.optimizer)["param_groups"]
        saved = state["param_groups"]
        if len(current) != len(saved) or any(a["params"] != b["params"] for a, b in zip(current, saved)):
            raise ValueError("Optimizer parameter grouping changed; cannot resume this checkpoint")
        options = [{k: deepcopy(v) for k, v in group.items() if k != "params"} for group in saved]
        original(self, state)
        for group, values in zip(self.optimizer.param_groups, options):
            group.update(values)

    load_state_dict._rirope_group_fix = True
    OptimizerState.load_state_dict = load_state_dict


def install_skipstep_state():
    """Save the rolling SkipStep window next to each DCP checkpoint."""
    import json
    import os
    from pathlib import Path
    import torch.distributed as dist
    from veomni.trainer.callbacks.checkpoint_callback import CheckpointerCallback
    from train import olmo3_patches

    save = CheckpointerCallback._save_checkpoint
    load = CheckpointerCallback._load_checkpoint
    if getattr(save, "_rirope_skipstep_state", False):
        return

    def save_checkpoint(self, state):
        save(self, state)
        gate = olmo3_patches._skip_gate
        if gate is not None and dist.get_rank() == 0:
            root = Path(self.trainer.args.train.checkpoint.save_path) / f"global_step_{state.global_step}"
            root.mkdir(parents=True, exist_ok=True)
            payload = {"step": state.global_step, "losses": list(gate._losses),
                       "grad_norms": list(gate._grad_norms), "total_skipped": gate.total_skipped,
                       "window": gate.window, "sigma": gate.sigma}
            temp = root / ".skipstep.json.tmp"
            temp.write_text(json.dumps(payload) + "\n")
            os.replace(temp, root / "skipstep.json")
        dist.barrier()

    def load_checkpoint(self):
        load(self)
        gate = olmo3_patches._skip_gate
        path = self.trainer.args.train.checkpoint.load_path
        if gate is None or path is None:
            return
        saved = Path(path) / "skipstep.json"
        if not saved.exists():
            raise FileNotFoundError(f"Missing SkipStep state for exact resume: {saved}. Use HF weights in a new run to start a fresh optimizer.")
        payload = json.loads(saved.read_text())
        if payload["step"] != self.trainer.state.global_step or payload["window"] != gate.window or payload["sigma"] != gate.sigma:
            raise ValueError("Checkpoint SkipStep state does not match the training recipe")
        gate._losses.clear()
        gate._losses.extend(payload["losses"])
        gate._grad_norms.clear()
        gate._grad_norms.extend(payload["grad_norms"])
        gate.total_skipped = payload["total_skipped"]

    save_checkpoint._rirope_skipstep_state = True
    CheckpointerCallback._save_checkpoint = save_checkpoint
    CheckpointerCallback._load_checkpoint = load_checkpoint
