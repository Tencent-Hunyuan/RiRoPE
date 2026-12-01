"""HELMET tasks re-budgeted in OLMo3 (stage3 rirope/nope) tokens at 256K.

Prepared data is supplied under HELMET_OLMO3_DATA_ROOT/<L>/: every prompt satisfies
ceil(0.95 * (L - G)) <= OLMo3 tokens <= L - G - 16, so olmes' runtime truncation never fires.
Each entry deep-copies the HELMET 131072 task it derives from (metrics, max_gen_toks, shots, tag)
and only swaps the data path / length knobs encoded in the name.

No 256K entry for RAG (kilt_*) or Re-rank (msmarco): their 1000-passage pools stop at ~113-133K
OLMo3 tokens and would need new retrieval.
"""

import copy
import os
from pathlib import Path

LENGTH = 262144

DATA_ROOT = Path(
    os.environ.get("HELMET_OLMO3_DATA_ROOT")
    or Path(__file__).resolve().parents[3] / "eval_datasets/helmet_olmo3_long_v1"
)

# 256K task name (without __LENGTH) -> (HELMET 131072 task it derives from, data path under DATA_ROOT/LENGTH)
OLMO3_LONG_TASKS = {
    "json_kv": ("json_kv", "json_kv/test.jsonl"),
    "recall_ruler_niah_mk_2": ("recall_ruler_niah_mk_2", "ruler/niah_multikey_2/validation.jsonl"),
    "recall_ruler_niah_mk_3": ("recall_ruler_niah_mk_3", "ruler/niah_multikey_3/validation.jsonl"),
    "recall_ruler_niah_mv": ("recall_ruler_niah_mv", "ruler/niah_multivalue/validation.jsonl"),
    # ICL is config-only: HELMET load_icl parses the shot count from the name
    "icl_trec_coarse_14402shot_balance": ("icl_trec_coarse_6600shot_balance", None),
    "icl_trec_fine_14310shot_balance": ("icl_trec_fine_6400shot_balance", None),
    "icl_banking77_12924shot_balance": ("icl_banking77_5900shot_balance", None),
    "icl_clinic150_16314shot_balance": ("icl_clinic150_7050shot_balance", None),
    "icl_nlu_18647shot_balance": ("icl_nlu_8296shot_balance", None),
    # ALCE rows carry their own budgeted top-k document list; 2000 (the GTR pool size) only caps the slice
    "alce_asqa_2000": ("alce_asqa_700", "alce/asqa.jsonl"),
    "alce_qampari_2000": ("alce_qampari_700", "alce/qampari.jsonl"),
    # strict-length subsets of natural documents (context pre-truncated with the OLMo3 tokenizer)
    "narrativeqa_strict": ("narrativeqa_130772", "narrativeqa"),
    "infbench_qa_eng_strict": ("infbench_qa_eng_130862", "infbench_qa_eng"),
    "infbench_choice_eng_strict": ("infbench_choice_eng_130862", "infbench_choice_eng"),
    "infbench_sum_eng_strict": ("infbench_sum_eng_129672", "infbench_sum_eng"),
    "multi_lexsum_strict": ("multi_lexsum_130372", "multi_lexsum"),
}


def extend_helmet_tasks(helmet_tasks: dict) -> None:
    for name, (source, relative) in OLMO3_LONG_TASKS.items():
        config = copy.deepcopy(helmet_tasks[f"{source}__131072"])
        config["data"] = str(DATA_ROOT / str(LENGTH) / relative) if relative else None
        helmet_tasks[f"{name}__{LENGTH}"] = config
