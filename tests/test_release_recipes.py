"""Check the recipe semantics that can silently change training or evaluation."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from train.launch import build_command
from evaluation.run import tasks_for

ROOT=Path(__file__).resolve().parents[1]


def test_optimizer_exclusion_is_a_list_and_horizons_are_distinct():
    for stage in (2,3):
        cfg=yaml.safe_load((ROOT/f'configs/stage{stage}.yaml').read_text())
        assert cfg['train']['optimizer']['no_decay_params']==['embed']
        assert cfg['train']['optimizer']['weight_decay']==.1
        assert cfg['train']['optimizer']['lr']==pytest.approx(2.07e-4)
        assert cfg['train']['optimizer']['lr_warmup_ratio']==0.0
        assert cfg['train']['pad_to_length'] is False
        assert cfg['model']['ops_implementation']['cross_entropy_loss_implementation']=='liger_kernel'


def test_exact_integer_warmup_steps_for_both_stages(monkeypatch):
    import torch
    from train import olmo3_patches  # noqa: F401
    from veomni.trainer import base as veomni_base

    monkeypatch.setenv("LR_WARMUP_STEPS", "200")
    for train_steps in (24000, 11921):
        param = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([param], lr=2.07e-4)
        sched = veomni_base.build_lr_scheduler(
            opt,
            train_steps=train_steps,
            lr=2.07e-4,
            lr_min=0.0,
            lr_decay_style="linear",
            lr_decay_ratio=1.0,
            lr_warmup_ratio=0.0,
            lr_start=0.0,
        )
        assert sched.lr_lambdas[0](0) == pytest.approx(0.0)
        assert sched.lr_lambdas[0](199) == pytest.approx(199 / 200)
        assert sched.lr_lambdas[0](200) == pytest.approx(1.0)
        assert sched.lr_lambdas[0](201) == pytest.approx((train_steps - 201) / (train_steps - 200))

    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([param], lr=2.07e-4)
    clamped = veomni_base.build_lr_scheduler(
        opt, train_steps=100, lr=2.07e-4, lr_min=0.0, lr_decay_style="linear", lr_warmup_ratio=0.0, lr_start=0.0
    )
    assert clamped.lr_lambdas[0](50) == pytest.approx(0.5)
    assert clamped.lr_lambdas[0](99) == pytest.approx(99 / 100)

    monkeypatch.setenv("LR_WARMUP_STEPS", "0")
    no_warmup = veomni_base.build_lr_scheduler(
        opt, train_steps=1000, lr=2.07e-4, lr_min=0.0, lr_decay_style="linear", lr_warmup_ratio=0.1, lr_start=0.0
    )
    assert no_warmup.lr_lambdas[0](0) == pytest.approx(1.0)

    monkeypatch.delenv("LR_WARMUP_STEPS", raising=False)
    ratio_fallback = veomni_base.build_lr_scheduler(
        opt, train_steps=1000, lr=2.07e-4, lr_min=0.0, lr_decay_style="linear", lr_warmup_ratio=0.1, lr_start=0.0
    )
    assert ratio_fallback.lr_lambdas[0](50) == pytest.approx(0.5)
    assert ratio_fallback.lr_lambdas[0](100) == pytest.approx(1.0)

    monkeypatch.setenv("LR_WARMUP_STEPS", "-1")
    with pytest.raises(ValueError, match="non-negative"):
        veomni_base.build_lr_scheduler(
            opt, train_steps=1000, lr=2.07e-4, lr_min=0.0, lr_decay_style="linear", lr_warmup_ratio=0.0, lr_start=0.0
        )


def test_stage3_rejects_wrong_positional_lineage(tmp_path):
    ckpt=tmp_path/'model';ckpt.mkdir();data=tmp_path/'data';data.mkdir()
    for rel in ('configs/stage2/rirope.json', 'configs/stage3/rirope.json', 'configs/tiny.json'):
        assert json.loads((ROOT/rel).read_text())['msa_rope_mode'] == 'rirope'
    (ckpt/'config.json').write_text((ROOT/'configs/stage2/nope.json').read_text())
    args=SimpleNamespace(stage=3,config=None,variant='rirope',model=ckpt,tokenizer=None,data=data,output=tmp_path/'run',
                         nodes=1,gpus=1,node_rank=0,master_addr='127.0.0.1',master_port=29500,
                         micro_batch=None,global_batch=None,context_length=None,train_tokens=None,
                         data_workers=0,resume='auto')
    with pytest.raises(ValueError,match='matching Stage-2'):
        build_command(args,[])
    (ckpt/'config.json').write_text((ROOT/'configs/stage2/rirope.json').read_text())
    cmd = build_command(args,[])
    assert str((ROOT/'configs/stage3/rirope.json').resolve()) in cmd


def test_helmet_full_and_subset_aggregation():
    args=SimpleNamespace(suite='helmet',length=8192,categories=None,benchmarks=None)
    assert tasks_for(args)==['helmet_all__8192::suite']
    args.length=262144
    assert tasks_for(args)==['helmet_all__262144::suite']
    args.categories=['recall','rag','rerank','icl']
    assert tasks_for(args)==['helmet_recall__262144::suite','helmet_icl__262144::suite']


def test_one_environment_and_paper_dependencies():
    import tomllib
    manifest=tomllib.loads((ROOT/'pyproject.toml').read_text())
    pixi=manifest['tool']['pixi']
    assert not pixi.get('environments')
    deps=pixi['pypi-dependencies']
    assert deps['torch']=='==2.9.1+cu129'
    assert deps['datasets']=='==2.21.0'
    assert deps['lm-eval']=='==0.4.3'
    assert deps['flash-attn']=='==2.8.3.post1'
    assert 'focus*' in manifest['tool']['setuptools']['packages']['find']['include']
    assert (ROOT/'focus/__init__.py').is_file()
    assert deps['rirope-olmes']['path']=='third_party/olmes'
    lock=yaml.safe_load((ROOT/'pixi.lock').read_text())
    assert set(lock['environments'])=={'default'}


def test_eval_worker_uses_the_current_environment(tmp_path):
    import os
    import sys
    from evaluation.run import runtime_env
    args=SimpleNamespace(data_root=tmp_path,judge_model=None,judge_base=None,
                         nli_model=None,length_tokenizer=None,gpus='0')
    env=runtime_env(args)
    assert env['PATH'].split(os.pathsep)[0]==str(Path(sys.executable).parent)
    assert env['PYTHONNOUSERSITE']=='1'
    pypath=env['PYTHONPATH'].split(os.pathsep)
    assert str(ROOT/'evaluation/bootstrap') in pypath
    assert str(ROOT) in pypath
    assert str(ROOT/'third_party/olmes') in pypath
