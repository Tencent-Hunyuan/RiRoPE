"""Exercise the actual optimizer load path, including PyTorch's empty-group case."""
import copy
import torch
from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict


def test_adamw_resume_preserves_group_options_and_next_update():
    from veomni.checkpoint.dcp_checkpointer import OptimizerState
    from train.checkpoint_compat import install
    install()
    torch.manual_seed(42)
    first=torch.nn.Linear(3,4)
    opt=torch.optim.AdamW([{'params':[], 'weight_decay':.1},
                          {'params':list(first.parameters()), 'weight_decay':0}],lr=.002,betas=(.9,.95))
    batch=torch.randn(2,3)
    first(batch).square().sum().backward();opt.step();opt.zero_grad()
    saved=copy.deepcopy(get_optimizer_state_dict(first,opt))
    second=copy.deepcopy(first)
    resumed=torch.optim.AdamW([{'params':[], 'weight_decay':.1},
                              {'params':list(second.parameters()), 'weight_decay':0}],lr=.001,betas=(.9,.999))
    OptimizerState(second,resumed).load_state_dict(saved)
    for actual,expected in zip(resumed.param_groups,opt.param_groups):
        for key in ['lr','betas','eps','weight_decay']:
            assert actual[key]==expected[key]
    for m,o in [(first,opt),(second,resumed)]:
        m(batch).square().sum().backward();o.step();o.zero_grad()
    for a,b in zip(first.parameters(),second.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_skipstep_roundtrip_replaces_history_and_creates_directory(tmp_path, monkeypatch):
    from collections import deque
    from types import SimpleNamespace as NS
    import torch.distributed as dist
    from veomni.trainer.callbacks.checkpoint_callback import CheckpointerCallback
    from train import olmo3_patches
    from train.checkpoint_compat import install_skipstep_state
    monkeypatch.setattr(CheckpointerCallback, "_save_checkpoint", lambda self, state: None)
    monkeypatch.setattr(CheckpointerCallback, "_load_checkpoint", lambda self: None)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "barrier", lambda: None)
    gate = NS(_losses=deque([1., 2.], maxlen=8), _grad_norms=deque([3., 4.], maxlen=8),
              window=8, sigma=6, total_skipped=1)
    monkeypatch.setattr(olmo3_patches, "_skip_gate", gate)
    state = NS(global_step=2)
    checkpoint = NS(save_path=str(tmp_path), load_path=str(tmp_path / "global_step_2"))
    callback = NS(trainer=NS(args=NS(train=NS(checkpoint=checkpoint)), state=state))
    install_skipstep_state()
    CheckpointerCallback._save_checkpoint(callback, state)
    gate._losses.append(99)
    gate._grad_norms.append(99)
    for _ in range(2):
        CheckpointerCallback._load_checkpoint(callback)
        assert list(gate._losses) == [1., 2.]
        assert list(gate._grad_norms) == [3., 4.]
        assert gate.total_skipped == 1
