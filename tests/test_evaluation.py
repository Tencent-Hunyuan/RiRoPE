"""Regression checks for the released OLMES integration, without API requests."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def asset_args(tmp_path, categories):
    return SimpleNamespace(suite="helmet", length=8192, categories=categories,
                           data_root=tmp_path, judge_model=None, judge_base=None,
                           nli_model=None, length_tokenizer=None, gpus="0", online=False)


def test_eval_offline_overrides_and_online_flag(tmp_path, monkeypatch):
    from evaluation.run import runtime_env
    args = asset_args(tmp_path, ["recall"])
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(name, "0")
    env = runtime_env(args)
    assert env["HF_HUB_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == "0"
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(name, "1")
    args.online = True
    env = runtime_env(args)
    assert env["HF_HUB_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == "0"


def test_helmet_preflight_checks_only_selected_dependencies(tmp_path):
    from evaluation.run import validate_assets
    args = asset_args(tmp_path, ["recall", "rag", "rerank", "icl"])
    validate_assets(args, {})
    args.categories = ["cite"]
    with pytest.raises(ValueError, match="nli-model"):
        validate_assets(args, {})
    (tmp_path / "config.json").write_text("{}")
    validate_assets(args, {"HELMET_NLI_MODEL": str(tmp_path)})
    args.categories = ["longqa"]
    with pytest.raises(ValueError, match="length-tokenizer"):
        validate_assets(args, {"HELMET_JUDGE_MODEL": "provider/model"})
    (tmp_path / "tokenizer_config.json").write_text("{}")
    with pytest.raises(ValueError, match="judge-model"):
        validate_assets(args, {"HELMET_LENGTH_TOKENIZER": str(tmp_path)})
    args.length = 262144
    validate_assets(args, {"HELMET_JUDGE_MODEL": "provider/model"})
    args.nli_model = tmp_path / "missing"
    with pytest.raises(ValueError, match="existing directory"):
        validate_assets(args, {"HELMET_JUDGE_MODEL": "provider/model"})


def test_all_frozen_tasks_registered():
    from oe_eval.configs.tasks import TASK_CONFIGS
    from oe_eval.tasks.oe_eval_tasks import TASK_REGISTRY
    assert not ({cfg['task_name'] for cfg in TASK_CONFIGS.values()} - set(TASK_REGISTRY))
    cfg = TASK_CONFIGS['gsm8k::olmo3:n8:v2']
    assert '\n\n' not in cfg['generation_kwargs']['stop_sequences']


def test_choice_parsing_uses_leading_option_not_later_answer():
    from oe_eval.tasks.oe_eval_tasks.helmet import GenericHelmetTask
    dummy = SimpleNamespace(task_config={'dataset_name':'infbench_choice_eng_strict__262144','use_chat_format':False},dataset={'post_process':lambda o,d: ({'exact_match':1.0},{})})
    doc={'prepend_text':'Answer:','answer':['A','A. First option']}
    for text,score in [(' \n A.',1.0),(' B. Later A. First option',0.0),('No answer A.',0.0)]:
        out=GenericHelmetTask._process_results(dummy,doc,[text])
        assert out['exact_match']==score


def test_rag_first_nonempty_line_matches_saved_rescore():
    from oe_eval.tasks.oe_eval_tasks.helmet import GenericHelmetTask
    from oe_eval.dependencies.HELMET.data import default_post_process
    dummy=SimpleNamespace(task_config={'dataset_name':'kilt_nq__8192','use_chat_format':False})
    doc={'answer':['Paris'],'prepend_text':'Answer:'}
    for text in ['\n Paris\nLondon', '\nLondon\nParis','Answer: Paris\nLondon']:
        expected,_=default_post_process({'output':'Answer:'+text.lstrip().split('\n')[0]},doc)
        got=GenericHelmetTask._process_results(dummy,doc,[text])
        assert got['substring_exact_match']==expected['substring_exact_match']


def test_narrative_judge_receives_full_continuation():
    from oe_eval.dependencies.HELMET.scripts.eval_gpt4_longqa import oe_eval_score_for_docs_longqa
    class Judge:
        def completions(self,prompts,**kwargs):
            assert 'first answer\nQuestion: next\nAnswer: later' in prompts[0][-1]['content']
            return [{'judge_text':'{"fluency":1,"correctness":3}','cost':0}]
    rows=[{'doc_id':0,'model_output':[{'continuation':' first answer\nQuestion: next\nAnswer: later '}]}]
    result=oe_eval_score_for_docs_longqa(Judge(),rows,{0:{'question':'q','answer':['a']}},{})
    assert result[0]['metrics']['judge_score']==3


def test_local_code_execution_passes_and_fails():
    from oe_eval.metrics.code_evals.code_eval_routes import code_eval_local
    items=[{'res_id':'a','completion':'def add(a,b): return a+b','test':'assert add(2,3)==5'},
           {'res_id':'b','completion':'def add(a,b): return a-b','test':'assert add(2,3)==5'}]
    out=code_eval_local(items,n_exe_workers=1)
    by_id={x['res_id']:x for x in out}
    assert by_id['a']['passed'] is True
    assert by_id['b']['passed'] is False


def test_all_resolved_fewshot_sources_exist():
    from oe_eval.configs.tasks import TASK_CONFIGS
    from oe_eval.tasks.oe_eval_tasks import TASK_REGISTRY
    from oe_eval.tasks.fewshot_sources import FEWSHOT_SOURCES
    for cfg in TASK_CONFIGS.values():
        name=cfg['task_name']
        if name.startswith(('ruler_','helmet_')):
            continue
        task=TASK_REGISTRY[name](task_name=name,task_config=cfg)
        source=task.task_config.get('fewshot_source')
        if source:
            assert source in FEWSHOT_SOURCES, (name,source)
