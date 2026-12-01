"""Run the paper OLMES tasks against a local HF checkpoint and existing data."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluation.device_map import build_device_map

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("recall", "rag", "rerank", "icl", "cite", "longqa", "summ")


def tasks_for(args):
    cfg = json.loads((ROOT / "configs/evaluation.json").read_text())
    if args.suite == "general":
        if args.benchmarks:
            return [cfg["general"][name] for name in args.benchmarks]
        return ["paper_general::suite"]
    if args.length not in cfg[f"{args.suite}_lengths"]:
        raise ValueError(f"Unsupported {args.suite} length: {args.length}")
    if args.suite == "ruler":
        prefix = "ruler_olmo3_all" if args.length >= 262144 else "ruler_all"
        return [f"{prefix}__{args.length}::suite"]
    categories = list(args.categories or CATEGORIES)
    if args.length == 262144:
        categories = [c for c in categories if c not in ("rag", "rerank")]
    if not categories:
        raise ValueError("No selected HELMET categories exist at this length")
    expected = [c for c in CATEGORIES if args.length < 262144 or c not in ("rag", "rerank")]
    if set(categories) == set(expected):
        return [f"helmet_all__{args.length}::suite"]
    return [f"helmet_{cat}__{args.length}::suite" for cat in categories]


def runtime_env(args):
    env = os.environ.copy()
    paths = [ROOT / "evaluation/bootstrap", ROOT, ROOT / "third_party/olmes"]
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    env["RIROPE_EVAL_REGISTRY"] = str(ROOT / "evaluation/registry.py")
    env["PYTHONNOUSERSITE"] = "1"
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["HF_HOME"] = str(args.data_root.resolve())
    env["HF_DATASETS_CACHE"] = str((args.data_root / "datasets").resolve())
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE"):
        if getattr(args, "online", False):
            env[name] = "0"
        else:
            env.setdefault(name, "1")
    env["HF_DATASETS_TRUST_REMOTE_CODE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["NLTK_DATA"] = str((args.data_root / "nltk_data").resolve())
    env["RULER_DATA_ROOT"] = str((args.data_root / "datasets/allenai--RULER").resolve())
    env["HELMET_DATA_ROOT"] = str((args.data_root / "datasets/princeton-nlp--HELMET").resolve())
    env["RULER_OLMO3_DATA_ROOT"] = str((args.data_root / "ruler_olmo3_long_v1").resolve())
    env["HELMET_OLMO3_DATA_ROOT"] = str((args.data_root / "helmet_olmo3_long_v1").resolve())
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    if args.judge_model:
        env["HELMET_JUDGE_MODEL"] = args.judge_model
    if args.judge_base:
        env["OPENAI_API_BASE"] = args.judge_base
    if args.nli_model:
        env["HELMET_NLI_MODEL"] = str(args.nli_model.resolve())
    if args.length_tokenizer:
        env["HELMET_LENGTH_TOKENIZER"] = str(args.length_tokenizer.resolve())
    if args.gpus:
        env["CUDA_VISIBLE_DEVICES"] = args.gpus
    return env


def validate_assets(args, env):
    """Fail before generation when a selected HELMET metric lacks its assets."""
    for name in ("nli_model", "length_tokenizer"):
        path = getattr(args, name)
        if path is not None and not path.is_dir():
            raise ValueError(f"--{name.replace('_', '-')} must be an existing directory: {path}")
    if args.suite != "helmet":
        return
    categories = set(args.categories or CATEGORIES)
    if args.length == 262144:
        categories -= {"rag", "rerank"}
    required = []
    if "cite" in categories:
        required.append(("HELMET_NLI_MODEL", "--nli-model", "config.json"))
    if args.length <= 131072 and categories & {"longqa", "summ"}:
        required.append(("HELMET_LENGTH_TOKENIZER", "--length-tokenizer", "tokenizer_config.json"))
    for variable, option, filename in required:
        value = env.get(variable)
        if not value or not (Path(value) / filename).is_file():
            raise ValueError(f"Selected HELMET categories require {option} (or {variable}) "
                             f"pointing to a local directory containing {filename}")
    if categories & {"longqa", "summ"} and not env.get("HELMET_JUDGE_MODEL", "").strip():
        raise ValueError("Selected HELMET categories require --judge-model or HELMET_JUDGE_MODEL; "
                         "configure the provider credentials in the environment too")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True, help="Existing HF caches and long-context benchmark files; see README")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--suite", choices=["general", "ruler", "helmet"], required=True)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--benchmarks", nargs="+", help="General benchmark names from configs/evaluation.json")
    p.add_argument("--categories", nargs="+", choices=CATEGORIES, help="HELMET subset; omit for the full paper suite")
    p.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--gpus-per-model", type=int, choices=[1,2,4,8], default=1)
    p.add_argument("--chunk-size", type=int, default=4096)
    p.add_argument("--chunk-threshold", type=int, default=32768)
    p.add_argument("--limit", type=int, help="Smoke limit per task; omit for paper evaluation")
    p.add_argument("--judge-model", help="Compatible provider/model alias (paper: DeepSeek-V4-Pro)")
    p.add_argument("--judge-base", help="Optional API endpoint; key is read from the provider environment")
    p.add_argument("--nli-model", type=Path, help="Existing T5 NLI checkpoint for citation evaluation")
    p.add_argument("--length-tokenizer", type=Path, help="Existing Llama-2 tokenizer for the original HELMET length convention")
    p.add_argument("--online", action="store_true", help="Allow Hugging Face downloads; overrides the offline environment flags")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not (args.model / "config.json").is_file() or not args.data_root.is_dir():
        p.error("model/config.json and data-root must exist")
    if args.workers < 1 or len(args.gpus.split(",")) != args.workers * args.gpus_per_model:
        p.error("Visible GPU count must equal workers * gpus-per-model")
    env = runtime_env(args)
    try:
        tasks = tasks_for(args)
        validate_assets(args, env)
    except (ValueError, KeyError) as error:
        p.error(str(error))
    config = json.loads((args.model / "config.json").read_text())
    if config.get("model_type") not in ("olmo3_dual_rope", "olmo3_msa_loggate"):
        p.error("Use an exported paper checkpoint with a registered model_type")
    model_args = {"model_path":str(args.model.resolve()), "max_length":args.length,
                  "add_bos_token":False, "chunk_prefill_size":args.chunk_size,
                  "chunk_prefill_threshold":args.chunk_threshold}
    if args.gpus_per_model > 1:
        if not config.get("layer_types"):
            interleave = config.get("full_attn_interleave", 4)
            config["layer_types"] = ["full_attention" if (i+1)%interleave==0 else "sliding_attention" for i in range(config["num_hidden_layers"])]
        model_args.update(parallelize=True, device_map_option=json.dumps(build_device_map(config,args.gpus_per_model)))
    task_args = {"use_chat_format": False}
    if args.limit is not None:
        if args.limit < 1:p.error("limit must be positive")
        task_args["limit"] = args.limit
    command = [sys.executable, "-m", "oe_eval.launch", "--model-type", "hf",
               "--model-args",json.dumps(model_args), "--task",*tasks,
               "--task-args",json.dumps(task_args),
               "--batch-size","1", "--gpus",str(args.workers*args.gpus_per_model),
               "--num-workers",str(args.workers), "--output-dir",str(args.output.resolve())]
    print(json.dumps(command,indent=2),flush=True)
    if args.dry_run:return
    if (args.output / "metrics-all.jsonl").exists():
        raise FileExistsError("Completed evaluation exists; choose a new output directory")
    args.output.mkdir(parents=True,exist_ok=True)
    record = {"suite":args.suite,"length":args.length,"tasks":tasks,"smoke_limit":args.limit,
              "checkpoint":str(args.model.resolve()),"batch_size":1,"workers":args.workers,
              "gpus_per_model":args.gpus_per_model,"judge_model":env.get("HELMET_JUDGE_MODEL"),
              "hf_hub_offline":env["HF_HUB_OFFLINE"],"hf_datasets_offline":env["HF_DATASETS_OFFLINE"],
              "chunk_size":args.chunk_size,"chunk_threshold":args.chunk_threshold}
    (args.output/"release_run.json").write_text(json.dumps(record,indent=2)+"\n")
    subprocess.run(command,cwd=ROOT,env=env,check=True)


if __name__ == "__main__":
    main()
