"""Raw-input OLMES adapter for OLMo3-native 256K/512K RULER data."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import List, Union

from oe_eval.components.instances import RequestInstance
from oe_eval.data.ruler_olmo3_long_tasks import RULER_OLMO3_LONG_TASKS
from oe_eval.dependencies.HELMET.data import default_post_process
from oe_eval.metrics.metric import GenericMetric
from oe_eval.tasks.base_task import Task
from oe_eval.tasks.utils import map_indexed
from oe_eval.utils import get_dict_with_defaults


def _default_data_root() -> Path:
    configured = os.environ.get("RULER_OLMO3_DATA_ROOT")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[4] / "eval_datasets/ruler_olmo3_long_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_ruler_olmo3_long_tasks() -> dict:
    return {
        f"ruler_olmo3_{name}": create_ruler_olmo3_long_task(name)
        for name in RULER_OLMO3_LONG_TASKS
    }


def create_ruler_olmo3_long_task(name):
    spec = RULER_OLMO3_LONG_TASKS[name]
    defaults = {
        "dataset_name": name,
        "model_max_length": spec["length"],
        "primary_metric": spec["metrics"][0],
        "generation_kwargs": {"max_gen_toks": 50},
        "metric_kwargs": {"metric_names": spec["metrics"], "model_judge": None},
    }

    class RulerOLMo3LongTask(GenericRulerOLMo3LongTask):
        TASK_CONFIG_DEFAULTS = get_dict_with_defaults(
            defaults,
            GenericRulerOLMo3LongTask.TASK_CONFIG_DEFAULTS,
        )

    return RulerOLMo3LongTask


class GenericRulerOLMo3LongTask(Task):
    VERSION = 1
    TASK_CONFIG_DEFAULTS = {
        "native_id_field": "index",
        "split": "validation",
        "limit": 100,
        "random_subsample_seed": 42,
        "num_shots": 0,
        "use_chat_format": False,
        "generation_kwargs": {
            "temperature": 0.0,
            "do_sample": False,
            "top_p": 1,
            "repetition_penalty": 1,
            "stop_sequences": [],
        },
        "context_kwargs": {
            "truncate_custom": False,
            "truncation_size_when_saved": 5000,
        },
    }

    def make_metrics(self):
        self._metrics = [
            GenericMetric(
                process_results_fn=self._process_results,
                extra_metric_names=["input_tokens", "saturated", "target_length"],
                **self.task_config["metric_kwargs"],
            )
        ]

    def download(self, data_dir=None, cache_dir=None, download_mode=None):
        root = Path(data_dir) if data_dir else _default_data_root()
        name = self.task_config["dataset_name"]
        spec = RULER_OLMO3_LONG_TASKS[name]
        length_root = root / str(spec["length"])
        manifest_path = length_root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"OLMo3 RULER data is incomplete: missing {manifest_path}. "
                "Supply the prepared data and its manifest under RULER_OLMO3_DATA_ROOT."
            )
        manifest = json.loads(manifest_path.read_text())
        if not manifest.get("complete"):
            raise ValueError(f"{manifest_path}: length generation is not complete")
        if manifest.get("target_length") != spec["length"]:
            raise ValueError(f"{manifest_path}: target length mismatch")
        source_task = spec["source_task"]
        task_manifest = manifest.get("tasks", {}).get(source_task)
        if not task_manifest:
            raise ValueError(f"{manifest_path}: missing task {source_task}")
        path = length_root / "data" / source_task / "validation.jsonl"
        if not path.is_file() or _sha256(path) != task_manifest.get("sha256"):
            raise ValueError(f"{path}: missing or does not match the pinned manifest")

        rows = []
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                required = {"index", "input", "outputs", "input_tokens", "target_length"}
                missing = required - row.keys()
                if missing:
                    raise ValueError(f"{path}:{line_number}: missing fields {sorted(missing)}")
                if row["target_length"] != spec["length"]:
                    raise ValueError(f"{path}:{line_number}: target length mismatch")
                rows.append(row)
        if len(rows) != task_manifest.get("num_samples"):
            raise ValueError(f"{path}: sample count does not match the manifest")
        self.dataset = rows

    def has_training_docs(self):
        return False

    def has_validation_docs(self):
        return True

    def has_test_docs(self):
        return False

    def validation_docs(self):
        return map_indexed(self._process_doc, self.dataset)

    def _process_doc(self, doc, index=1):
        result = dict(doc)
        result.setdefault("index", index)
        result["answer"] = result["outputs"]
        return result

    def doc_to_text(self, doc):
        return doc["input"]

    def doc_to_target(self, doc):
        return doc["answer"]

    def fewshot_context(self, doc, num_fewshot, **kwargs):
        if num_fewshot != 0:
            raise ValueError("OLMo3 RULER prompts already contain the complete benchmark input")
        if kwargs.get("use_chat_format") or self.task_config.get("use_chat_format"):
            raise ValueError("OLMo3 RULER long data uses the base/raw prompt format")
        return doc["input"]

    def construct_requests(
        self,
        doc: dict,
        ctx: Union[str, list, dict],
        doc_id: int,
    ) -> List[RequestInstance]:
        if not isinstance(ctx, str):
            raise TypeError("OLMo3 RULER long prompts must remain raw strings")
        if self.model is None:
            raise ValueError("OLMo3 RULER long request construction requires the model tokenizer")
        if self.model_config.get("add_bos_token"):
            raise ValueError("OLMo3 RULER long data requires add_bos_token=False")
        input_tokens = len(self.model.tokenizer.encode(ctx, add_special_tokens=False))
        recorded = doc.get("input_tokens")
        if recorded != input_tokens:
            raise ValueError(
                f"RULER input token mismatch for index {doc.get('index')}: "
                f"manifest={recorded}, runtime={input_tokens}"
            )
        generation = self.task_config["generation_kwargs"].copy()
        max_gen_toks = generation["max_gen_toks"]
        model_limit = self.task_config.get("model_max_length")
        if not isinstance(model_limit, int):
            raise ValueError("OLMo3 RULER long tasks require an explicit model_max_length")
        if input_tokens + max_gen_toks > model_limit:
            raise ValueError(
                f"RULER prompt would be truncated: {input_tokens}+{max_gen_toks}>{model_limit}"
            )
        generation["truncate_context"] = False
        request_doc = dict(doc)
        request_doc["input_tokens"] = input_tokens
        return self.construct_basic_generation_requests(
            request_doc,
            ctx,
            doc_id,
            label=request_doc["answer"],
            generation_kwargs=generation,
        )

    def _process_results(self, doc, responses):
        prediction = responses[0]
        name = self.task_config["dataset_name"]
        spec = RULER_OLMO3_LONG_TASKS[name]
        answers = doc["answer"]
        if spec["tag"] == "qa":
            metrics, additional = default_post_process({"output": prediction}, doc)
        else:
            metrics = {
                "ruler_recall": sum(answer.lower() in prediction.lower() for answer in answers)
                / len(answers)
            }
            additional = {"parsed_output": prediction}
        return {
            **additional,
            **metrics,
            "input_tokens": doc["input_tokens"],
            "saturated": bool(doc.get("saturated", False)),
            "target_length": doc["target_length"],
        }
